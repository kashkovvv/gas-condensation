#!/bin/sh
set -eu

cd "$(dirname "$0")"
build_dir=$(mktemp -d .report-build.XXXXXX)
trap 'rm -rf "$build_dir"' EXIT

for pass in 1 2; do
    xelatex -halt-on-error -file-line-error -interaction=nonstopmode \
        -output-directory="$build_dir" report.tex
done
mv "$build_dir/report.pdf" report.pdf
