"""Pure manifest commands stay independent of torch/Fairseq/data preparation."""
from __future__ import annotations
import argparse
import hashlib
import torch
import json
from pathlib import Path
from .config import load_experiment, canonical_json
from .manifest import generate_rows, write_manifest, validate_manifest, select_run
from .train import configure_runtime, initialize_model, digest, verify_completion, exclusive_lock
from .models import model_provenance
from .data import load_bundle
from .optim import build_optimizer
from .provenance import capture_provenance
from .evaluation import image_metrics, translation_metrics
    

def parser():
    # CLI에서 허용할 명령과 옵션을 정의한다. 실제 실행은 main()에서 분기한다.
    # 공통 옵션(--config, --manifest)은 하위 명령보다 앞에 적는다.
    # 예: python -m sfh.cli --config experiment.yaml run --index 0
    p = argparse.ArgumentParser(description=__doc__)
    # 실험 설정의 단일 원본 YAML 경로. 생략하면 현재 작업 폴더의 experiment.yaml.
    p.add_argument("--config", default="experiment.yaml")
    # 한 줄에 학습 설정 하나를 저장한 JSONL 경로. 상대 경로는 현재 작업 폴더 기준.
    p.add_argument("--manifest", default="manifests/runs.jsonl")

    # generate/run 등의 하위 명령을 하나 선택해야 한다.
    # 선택한 이름은 args.command에 저장된다(required=True: 명령 생략 불가).
    sub = p.add_subparsers(dest="command", required=True)
    # YAML의 OAT 후보를 펼쳐 중심 설정을 중복 제거하고 manifest를 생성한다.
    sub.add_parser("generate")
    # 저장된 manifest가 현재 YAML과 일치하는지, 중복·누락이 없는지 검사한다.
    sub.add_parser("check")
    # 각 방법의 기준 설정 목록과 center_index/index/run_id 대응 관계를 출력한다.
    sub.add_parser("centers")

    # 데이터 다운로드·전처리·split 및 전체 epoch의 고정 batch 순서를 준비한다.
    pr = sub.add_parser("prepare")
    # 준비할 workload 선택. all(기본값)이면 CIFAR와 IWSLT를 모두 준비한다.
    pr.add_argument("--workload", choices=["cifar10_wrn16_8", "iwslt14_lstm", "all"], default="all")

    # manifest에서 선택한 설정 하나를 학습하거나 checkpoint에서 재개한다.
    rn = sub.add_parser("run")
    # 아래 세 선택 방법 중 정확히 하나만 지정한다(동시 지정·모두 생략 불가).
    group = rn.add_mutually_exclusive_group(required=True)
    # 전체 runs.jsonl에서 고를 행의 0부터 시작하는 index. 예: --index 0.
    group.add_argument("--index", type=int)
    # manifest에 저장된 고유 run_id 문자열로 선택한다.
    group.add_argument("--run-id")
    # 전체 행이 아닌 '중심 설정 목록'의 0부터 시작하는 번호로 선택한다.
    # 현재 YAML에서는 여섯 중심 설정이며, smoke array의 task ID가 이 번호다.
    group.add_argument("--center-index", type=int)
    # 생략: 새 학습 / --resume만 지정: 해당 run의 resume.pt 자동 선택 /
    # --resume PATH: 지정 checkpoint 사용. nargs='?'는 옵션 값 생략을 허용하고,
    # const='auto'는 값 없이 --resume을 썼을 때 args.resume에 넣을 문자열이다.
    # 직접 지정한 상대 checkpoint 경로는 현재 작업 폴더 기준으로 사용한다.
    rn.add_argument("--resume", nargs="?", const="auto")
    # 지정한 수의 optimizer update까지만 수행하는 smoke 실행. 생략하면 본실험.
    # 본실험의 전체 T와 warmup W는 그대로 두고 첫 N updates만 수행한다.
    rn.add_argument("--smoke-updates", type=int)
    # smoke 평가에서 사용할 validation batch 수(기본 2). 본실험은 전체 validation.
    # CIFAR의 training-only BN 보정 batch 수는 YAML의 별도 설정을 따른다.
    rn.add_argument("--smoke-eval-batches", type=int, default=2)

    # 저장된 본실험 결과를 모아 요약표와 sensitivity plot을 생성한다.
    ag = sub.add_parser("collect")
    # 요약 JSON/CSV와 plot을 저장할 폴더. 기본값은 현재 작업 폴더의 analysis/.
    ag.add_argument("--destination", default="analysis")
    # workload별 공통 절대 성능 목표를 지정한 JSON 파일 경로(accuracy %, NLL nats).
    # 이 파일의 상대 경로도 현재 작업 폴더 기준이다.
    # 생략하면 같은 workload/family의 최종 validation 최적값과 허용 오차로 계산한다.
    ag.add_argument("--common-targets", help="JSON mapping workload to absolute validation target")

    # official test를 사용하기 전 YAML·manifest·코드 hash로 설정/평가 규칙을 동결한다.
    sub.add_parser("freeze-test")
    # 동결된 규칙과 검증된 본실험 final checkpoint를 사용해 official test를 평가한다.
    te = sub.add_parser("test")
    # test도 아래 두 방법 중 정확히 하나로 평가할 run을 선택한다.
    tg = te.add_mutually_exclusive_group(required=True)
    # official test를 평가할 설정의 전체 manifest index(0부터 시작).
    tg.add_argument("--index", type=int)
    # official test를 평가할 설정의 고유 run_id 문자열.
    tg.add_argument("--run-id")
    return p


def main():
    # 1. 터미널 인자를 읽고 YAML을 검증한다.
    # config/manifest의 상대 경로는 현재 작업 폴더 기준으로 절대 경로화한다.
    args = parser().parse_args()
    config_path = Path(args.config).resolve()
    # YAML이 들어 있는 폴더를 프로젝트 기준 경로로 사용한다.
    root = config_path.parent
    manifest_path = Path(args.manifest).resolve()
    experiment = load_experiment(config_path)

    # 2. 설정 목록 생성/검사 명령: 데이터 준비·모델 생성·학습을 호출하지 않는다.
    if args.command == "generate":
        # 현재 YAML로 manifest를 생성하고 다시 검사한 결과를 JSON으로 출력한다.
        write_manifest(config_path, manifest_path)
        print(json.dumps(validate_manifest(config_path, manifest_path), indent=2))
        return
    if args.command == "check":
        # 파일을 다시 생성하지 않고 현재 manifest의 일치 여부만 확인한다.
        print(json.dumps(validate_manifest(config_path, manifest_path), indent=2))
        return

    # 3. YAML로 설정 목록을 계산하고 각 방법의 공통 중심 설정을 찾는다.
    # 중심 행 하나는 LR·WD·beta1의 세 membership을 모두 가지며 모두 is_center=True다.
    rows = generate_rows(experiment)
    centers = [row for row in rows if len(row["sweep_memberships"]) == 3 and all(m["is_center"] for m in row["sweep_memberships"])]
    
    if args.command == "centers":
        # 저장된 manifest가 최신인지 확인한 뒤 smoke용 번호와 실제 run의 대응을 출력한다.
        validate_manifest(config_path, manifest_path)
        print(json.dumps([{"center_index": i, "index": r["index"], "run_id": r["run_id"]} for i, r in enumerate(centers)], indent=2))
        return
    
    def local_path(value):
        # YAML의 data/output 경로는 위 공통 CLI 경로와 달리 YAML 폴더를 기준으로 한다.
        # 절대 경로가 설정되어 있으면 그대로 사용한다.
        path = Path(value)
        return path if path.is_absolute() else root / path
    data_root = local_path(experiment["paths"]["data"])
    output_root = local_path(experiment["paths"]["output"])

    # 4. 데이터 준비: optimizer별로 반복 준비하지 않고 workload당 한 번만 호출한다.
    # 이 분기는 현재 YAML에서 계산한 설정을 사용하며 저장된 runs.jsonl을 읽지 않는다.
    if args.command == "prepare":
        from .data import prepare
        seen = set()
        for row in centers:
            # 이미 준비를 호출한 workload 및 --workload에서 선택하지 않은 항목은 건너뛴다.
            if row["workload"] in seen or args.workload not in ("all", row["workload"]):
                continue
            seen.add(row["workload"])
            # 완료 데이터는 checksum 검사 후 재사용하고, 새 데이터는 전처리와
            # 전체 batch manifest 저장을 수행한다. 여기서는 학습·평가를 하지 않는다.
            print(json.dumps(prepare(row["resolved_config"], data_root), indent=2))
        return

    # 이후 명령은 저장된 실험 행을 사용하므로 YAML과 manifest의 전체 일치를 확인한다.
    # YAML을 수정하고 목록을 갱신하지 않았다면 여기서 오류로 중단한다.
    validate_manifest(config_path, manifest_path)

    # 5. 결과 수집: 완료 artifact를 검증하고 final validation 성능과 실패 상태를 집계한다.
    if args.command == "collect":
        from .analysis import collect_results
        # 선택적 공통 목표 파일을 읽는다. 미지정(None)이면 분석 코드가 목표를 계산한다.
        targets = json.loads(Path(args.common_targets).read_text()) if args.common_targets else None
        print(json.dumps(collect_results(manifest_path, output_root, Path(args.destination), common_targets=targets,
                                       experiment_path=config_path), indent=2))
        return

    # 6. 단일 설정 학습: 선택 → smoke/resume 옵션 해석 → 실제 runner 호출.
    if args.command == "run":
        from .train import run
        if args.center_index is not None:
            # 중심 목록 번호를 전체 manifest의 실제 행으로 변환한다.
            if not 0 <= args.center_index < len(centers):
                raise ValueError("center-index outside center list")
            row = centers[args.center_index]
        else:
            # 전체 행 index 또는 고유 run_id로 설정 하나를 선택한다.
            row = select_run(config_path, manifest_path, index=args.index, run_id=args.run_id)
        if args.smoke_updates is not None and args.smoke_updates <= 0:
            raise ValueError("smoke-updates must be positive")
        resume = args.resume
        if resume == "auto":
            # --resume에 경로가 없으면 같은 run/namespace의 마지막 재개 파일을 찾는다.
            # smoke와 production의 결과·checkpoint 경로를 구분한다.
            namespace = "smoke" if args.smoke_updates is not None else "production"
            resume = output_root / namespace / row["run_id"] / "resume.pt"
        # runner가 데이터/초기 state/optimizer를 준비하고 학습·validation·저장을 수행한다.
        # 이 CLI 자체는 sbatch를 제출하거나 실패 작업을 자동 재시작하지 않는다.
        result = run(row, project_root=root, data_root=data_root,
            output_root=output_root, resume=resume, smoke_updates=args.smoke_updates,
            smoke_eval_batches=args.smoke_eval_batches, experiment_path=config_path)
        print(json.dumps(result, indent=2))
        if result["status"] == "interrupted":
            # checkpoint를 남기고 중단된 실행을 정상 완료로 처리하지 않도록
            # 셸/Slurm에 0이 아닌 종료 코드 75를 전달한다.
            raise SystemExit(75)
        return
    
    # 7. 여기까지 return하지 않은 명령은 freeze-test 또는 test다.
    # official test 사용 전후에 같은 YAML·manifest·소스 코드인지 확인할 계약을 만든다.
    from .checkpoint import atomic_json
    from .provenance import file_sha256, source_tree_hash
    freeze_path = root / "manifests" / "test_freeze.json"
    contract = {"experiment_sha256": file_sha256(config_path),
                "runs_sha256": file_sha256(manifest_path), "project_source": source_tree_hash(root)["sha256"],
                "rule": "official test used only after this immutable freeze; never tune on test"}
    if args.command == "freeze-test":
        if freeze_path.exists():
            # 이미 동결한 계약과 다르면 덮어쓰지 않는다. 같으면 기존 계약을 재사용한다.
            if json.loads(freeze_path.read_text()) != contract:
                raise RuntimeError("Existing immutable test freeze differs; use a new project for a new study")
        else:
            # 쓰는 도중 중단되어 불완전한 JSON이 남지 않도록 원자적으로 저장한다.
            atomic_json(contract, freeze_path)
        print(str(freeze_path))
        return

    # 8. official test 평가: 동결 파일이 존재하고 현재 계약과 일치해야 진행한다.
    if not freeze_path.exists() or json.loads(freeze_path.read_text()) != contract:
        raise RuntimeError("Test evaluation requires matching immutable freeze-test contract")
    
    # 평가할 본실험 행과 실제 적용 설정을 선택한다.
    row = select_run(config_path, manifest_path, index=args.index, run_id=args.run_id)
    cfg = row["resolved_config"]
    # 저장된 본실험과 동일한 데이터·초기 state·optimizer 출처를 재구성한다.
    # 아래에서는 학습 update를 수행하지 않고 완료 run의 provenance를 검증한다.
    device = configure_runtime(cfg)
    bundle = load_bundle(cfg, data_root)
    model, initial_path = initialize_model(cfg, bundle, data_root / "initial_states", device)
    optimizer, _ = build_optimizer(model, cfg, bundle.total_updates)
    provenance = capture_provenance(root, optimizer)
    # 새 평가 작업의 Job ID/배정 노드는 원 학습 작업과 다를 수 있으므로
    # Slurm 관측 정보는 재사용 여부를 판정하는 provenance hash에서 제외한다.
    provenance.pop("slurm", None)
    provenance["initial_state_sha256"] = file_sha256(initial_path)
    provenance["dataset_manifest_hash"] = bundle.dataset_manifest_hash
    provenance["model"] = model_provenance(cfg)
    provenance["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    folder = output_root / "production" / row["run_id"]
    # 같은 run의 학습/평가 작업이 결과 파일을 동시에 변경하지 못하도록 lock을 잡는다.
    with exclusive_lock(folder / ".run.lock"):
        # completed 상태, 전체 T updates, 설정·데이터·provenance 및 artifact hash를 검사한다.
        if not verify_completion(folder, row, bundle.dataset_manifest_hash, digest(provenance), bundle.total_updates):
            raise RuntimeError("Test requires a verified completed production final checkpoint")
        target = folder / "frozen_test.json"
        if target.exists():
            # 같은 동결 계약으로 이미 평가한 결과가 있으면 다시 평가하지 않고 출력한다.
            previous = json.loads(target.read_text())
            if previous["freeze"] != contract:
                raise RuntimeError("Stored test contract mismatch")
            print(json.dumps(previous, indent=2))
            return
        # 주평가 대상인 마지막 checkpoint의 평가용 snapshot을 불러온다.
        # SF의 x 파라미터 및 CIFAR 평가용 BN 통계가 이미 저장된 상태이며,
        # 학습 재개용 y/BN 상태를 담은 checkpoint와 용도를 구분한다.
        evaluation_state = torch.load(folder / "final_eval.pt", map_location=device, weights_only=False)
        model.load_state_dict(evaluation_state["model"], strict=True)
        model.eval()
        # gradient 계산 없이 official test 전체를 평가한다.
        with torch.no_grad():
            if cfg["task"] == "image_classification":
                metrics = image_metrics(model, bundle.eval_batches("test"), device)
            else:
                metrics = translation_metrics(model, bundle.task, bundle.eval_batches("test"), cfg["evaluation"]["translation"], device)
        # test 결과를 validation/튜닝 결과와 분리해 저장하고 동결 계약을 함께 기록한다.
        result = {"freeze": contract, "run_id": row["run_id"], "metrics": metrics,
                  "checkpoint": "final_eval.pt", "used_for_tuning": False}
        atomic_json(result, target)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
