#!/bin/sh
# A gate for any CI system that runs a shell. It passes all its arguments on:
#
#   sh gate.sh --provider anthropic --model MODEL --n 5 --repeats 3 --max-calls 80 --yes
#   sh gate.sh --provider anthropic --from-responses FOLDER
#   CACHECHECK_COMMAND=llm-cachecheck-local sh gate.sh --model TAG
#
# The first line sends paid calls and needs the key in ANTHROPIC_API_KEY. The second sends
# nothing. The third checks a server on this computer, see reference/LOCAL.md for its options.
# It writes cachecheck.json, cachecheck.md and cachecheck-junit.xml here. A file that has one of
# these names already is not deleted. It first gets a name with the date and .old at the end.
# Exit status: 1 for a divergence, 0 for no difference, and 0 with a warning for no verdict. Set
# CACHECHECK_STRICT=1 to get 2 for no verdict. If the command is not installed, 127. If the command
# ends with 0 or 1 but wrote no report, nothing was checked, as with --dry-run. That gives 2 always.
code=0
end="$(date -u +%Y-%m-%dT%H%M%SZ).$$.old"
for file in cachecheck.json cachecheck.md cachecheck-junit.xml; do
  if [ -e "$file" ]; then
    if [ -e "$file.$end" ] || ! mv "$file" "$file.$end"; then
      echo "CacheCheck checked nothing: $file is in the way and could not be moved."
      exit 2
    fi
    echo "The earlier file $file was kept as $file.$end."
  fi
done
"${CACHECHECK_COMMAND:-llm-cachecheck-hosted}" "$@" --no-text --out cachecheck.json \
  --markdown cachecheck.md --junit cachecheck-junit.xml || code=$?
if [ "$code" -le 1 ] && [ ! -s cachecheck.json ]; then
  echo "CacheCheck checked nothing: the command ended with exit $code and wrote no report."
  exit 2
fi
case "$code" in
  0) echo "CacheCheck: no difference in these probes." ;;
  1) echo "CacheCheck: a probe gave another answer with the cache. See cachecheck.md."; exit 1 ;;
  2) echo "WARNING: CacheCheck gave no verdict (exit 2). This is no finding and no pass."
     if [ "${CACHECHECK_STRICT:-0}" = 1 ]; then exit 2; fi ;;
  *) echo "CacheCheck did not run (exit $code)."; exit "$code" ;;
esac
exit 0
