#!/usr/bin/env bash
# Run only from a compute allocation. Official Fairseq preprocessing rules,
# with immutable source revisions and fail-if-output-exists protection.
set -euo pipefail
dest=${1:?output data directory required}
merges=${2:?BPE merge count required}
src=${3:?source language required}
tgt=${4:?target language required}
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ $src == de && $tgt == en ]] || { echo 'Only IWSLT14 de-en is supported' >&2; exit 2; }
[[ ! -e "$dest/text" && ! -e "$dest/bin" ]] || { echo 'Refusing to overwrite prepared corpus' >&2; exit 2; }
mkdir -p "$dest/tools" "$dest/orig" "$dest/text/tmp"
clone_pin() {
    local url=$1 revision=$2 path=$3
    local expected_commit actual_commit
    if [[ ! -d "$path/.git" ]]; then
        [[ ! -e "$path" ]] || { echo "Existing non-git tool: $path" >&2; exit 2; }
        git init -q "$path"
        git -C "$path" remote add origin "$url"
        git -C "$path" fetch -q --depth 1 origin "$revision"
        git -C "$path" checkout -q --detach FETCH_HEAD
    fi
    # Annotated tags have their own object hash. Compare the resolved commit to
    # HEAD, rather than comparing a tag object's hash directly to a commit hash.
    expected_commit=$(git -C "$path" rev-parse --verify "${revision}^{commit}")
    actual_commit=$(git -C "$path" rev-parse HEAD)
    [[ $actual_commit == "$expected_commit" ]] || {
        printf 'Source revision mismatch: path=%s revision=%s expected_commit=%s actual_commit=%s\n' \
            "$path" "$revision" "$expected_commit" "$actual_commit" >&2
        exit 2
    }
    [[ -z $(git -C "$path" status --porcelain) ]] || {
        printf 'Modified preprocessing source: %s\n' "$path" >&2
        exit 2
    }
}
clone_pin https://github.com/moses-smt/mosesdecoder.git 08e782040189e0abb3b43a4ec9245e6179e39eca "$dest/tools/mosesdecoder"
clone_pin https://github.com/rsennrich/subword-nmt.git 7bae758b2eac35168790ad9b617b668d541b44f2 "$dest/tools/subword-nmt"
scripts="$dest/tools/mosesdecoder/scripts"
tokenizer="$scripts/tokenizer/tokenizer.perl"
lowercase="$scripts/tokenizer/lowercase.perl"
clean="$scripts/training/clean-corpus-n.perl"
bpe="$dest/tools/subword-nmt/subword_nmt"
archive="$dest/orig/de-en.tgz"
[[ -f "$archive" ]] || curl --fail --location --retry 0 https://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz -o "$archive.partial"
if [[ -f "$archive.partial" ]]; then mv "$archive.partial" "$archive"; fi
# Downloaded inputs stay inside this independent project. No existing dataset
# is edited or inferred from another experiment.
tar -xzf "$archive" -C "$dest/orig"
tmp="$dest/text/tmp"
for lang in "$src" "$tgt"; do
    grep -v '<url>\|<talkid>\|<keywords>' "$dest/orig/de-en/train.tags.de-en.$lang" |
      sed -e 's/<title>//g' -e 's/<\/title>//g' -e 's/<description>//g' -e 's/<\/description>//g' |
      perl "$tokenizer" -threads 8 -l "$lang" > "$tmp/train.tags.de-en.tok.$lang"
done
perl "$clean" -ratio 1.5 "$tmp/train.tags.de-en.tok" "$src" "$tgt" "$tmp/train.tags.de-en.clean" 1 175
for lang in "$src" "$tgt"; do
    perl "$lowercase" < "$tmp/train.tags.de-en.clean.$lang" > "$tmp/train.tags.de-en.$lang"
    awk 'NR%23 == 0' "$tmp/train.tags.de-en.$lang" > "$tmp/valid.$lang"
    awk 'NR%23 != 0' "$tmp/train.tags.de-en.$lang" > "$tmp/train.$lang"
    : > "$tmp/test.$lang"
    for component in dev2010 dev2012 tst2010 tst2011 tst2012; do
        family=TED
        [[ $component != dev2012 ]] || family=TEDX
        xml="$dest/orig/de-en/IWSLT14.$family.$component.de-en.$lang.xml"
        grep '<seg id' "$xml" |
          sed -e 's/<seg id="[0-9]*">\s*//g' -e 's/\s*<\/seg>\s*//g' -e "s/’/'/g" |
          perl "$tokenizer" -threads 8 -l "$lang" |
          perl "$lowercase" >> "$tmp/test.$lang"
    done
done
cat "$tmp/train.$src" "$tmp/train.$tgt" > "$tmp/train.joint"
python "$bpe/learn_bpe.py" -s "$merges" < "$tmp/train.joint" > "$dest/text/bpe.codes"
for lang in "$src" "$tgt"; do
    for split in train valid test; do
        python "$bpe/apply_bpe.py" -c "$dest/text/bpe.codes" < "$tmp/$split.$lang" > "$dest/text/$split.$lang"
    done
done
# Vocabularies are separate per language, both learned only from training.
python -m fairseq_cli.preprocess --source-lang "$src" --target-lang "$tgt" \
    --trainpref "$dest/text/train" --validpref "$dest/text/valid" \
    --testpref "$dest/text/test" --destdir "$dest/bin" --workers 4 \
    --dataset-impl mmap --thresholdsrc 0 --thresholdtgt 0 --padding-factor 8
