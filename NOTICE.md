# Third-party notices and provenance

## CVPR 2026 author kit

The following files in `paper/` come from the official CVPR 2026 author kit:

- `cvpr.sty`
- `preamble.tex`
- `ieeenat_fullname.bst`

Source: https://github.com/cvpr-org/author-kit (archive tag `CVPR2026-v1-latex`). The files are byte-identical to the official kit and are not relicensed by this repository's MIT license.

## Fonts

`paper/fonts/` contains TeX Gyre Termes, Heros, and Cursor OpenType fonts under the GUST Font License (`paper/fonts/GUST-FONT-LICENSE.txt`). They are used via `fontspec` to avoid XeTeX fallback on legacy `TU/ptm`, `TU/phv`, and `TU/pcr` font families.

## Board demo image

`paper/figures/fig2_board_demo.png` is cropped from the author's own undergraduate thesis PDF (page 50, embedded image) for the board-validation section of the course paper.

## Code and templates

The compiler and MLIR source in this repository are the project's implementation. The fixed ABI/layout module and legacy template files describe target addresses, symbols, and code-template structure; they do not contain third-party reference payloads, activation residue, proprietary model weights, or private RTL/VHDL.

All other files are covered by the MIT License in `LICENSE`.
