# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/mavenets-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| mavenets (SztainLab/mavenets @ b30cb161) | MIT, Copyright (c) 2025 SztainLab | https://github.com/SztainLab/mavenets | vendored under `mavenets/` (see `mavenets/VENDORED.md`); licence text in `third_party/mavenets-LICENSE-MIT.txt` |
| Weights | none |  | both architectures train from scratch |
