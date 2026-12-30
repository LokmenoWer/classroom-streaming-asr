#!/bin/sh
# Run with OpenJDK 17+ after Gradle has fetched the unit test dependencies.
set -eu
cd "$(dirname "$0")/.."
src=app/src/main/java/moe/pigqwq/classroomasr
json_dir="${GRADLE_USER_HOME:-$HOME/.gradle}/caches/modules-2/files-2.1/org.json/json/20240303"
set -- "$json_dir"/*/json-20240303.jar
if [ ! -f "$1" ]; then
    echo 'Run sh gradlew testDebugUnitTest first to cache the JSON dependency.' >&2
    exit 1
fi
json="$1"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
if [ -n "${JAVA_HOME:-}" ]; then
    PATH="$JAVA_HOME/bin:$PATH"
fi
javac --release 17 -encoding UTF-8 -cp "$json" -d "$out" \
    "$src/AudioBacklog.java" "$src/ProtocolCodec.java" "$src/DiffEngine.java" \
    "$src/DocumentStore.java" benchmarks/TranscriptBenchmark.java
java -Xms128m -Xmx256m -cp "$json:$out" moe.pigqwq.classroomasr.TranscriptBenchmark
