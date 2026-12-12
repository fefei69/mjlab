#!/bin/bash
# Pack the report's sources into logs/report2_latex.zip: every file report.tex
# needs, in one folder, after checking that it compiles there.
set -e
cd "$(dirname "$0")"
tectonic=${TECTONIC:-/home/cpw/miniconda3/envs/tex/bin/tectonic}
out=../../logs/report2_latex
rm -rf $out $out.zip
mkdir -p $out
cp report.tex teaser_figure.tex teaser_none.jpg teaser_ours.jpg \
  scene_seq_figure.tex scene_seq_blender.jpg system_figure.tex tilt_seq.pdf \
  ../references.bib $out/
sed -i 's#\.\./references#references#g' $out/report.tex
(cd $out && $tectonic report.tex > /dev/null 2>&1 && pdfinfo report.pdf | grep Pages)
rm -f $out/report.pdf
(cd ../../logs && zip -qr report2_latex.zip report2_latex && rm -r report2_latex)
echo "packed logs/report2_latex.zip"
