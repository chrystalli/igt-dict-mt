# Published dictionaries (Dictionaria CLDF v1.2, and two grammar word lists in the same tables; CC BY 4.0)

Used by the published-dictionary inputs (`igt_dict_mt.published`). Only `entries.csv` (headwords, variant and inflected forms) and `senses.csv` (English sense
descriptions) are kept; the dictionaries' example sentences are not used, since they may repeat the IGT.

- `kalamang/`: Visser, Eline. 2020. Kalamang dictionary. Dictionaria 13. 1-2737.
  https://dictionaria.clld.org/contributions/kalamang, release v1.2 (https://doi.org/10.5281/zenodo.5526419,
  zip sha256 d37a7813335a24e91f0dedb29396763e240451e702b8ef76f0b965f45f3aa92c).
- `sanzhi/`: Forker, Diana. 2019. Sanzhi Dargwa dictionary. Dictionaria 5. 1-5533.
  https://dictionaria.clld.org/contributions/sanzhi, release v1.2 (https://doi.org/10.5281/zenodo.5526509,
  zip sha256 da8b001cbae2a144fd1b1f93b0eadde08a31afd048edaa8c2f175cbac8b2a34a).

- `palula/`: Liljegren, Henrik. 2019. Palula dictionary. Dictionaria 3. 1-2700.
  https://dictionaria.clld.org/contributions/palula, release v1.2 (https://doi.org/10.5281/zenodo.5526477,
  zip sha256 0ca3ef3f68b3ebaca07f5102d16452e3e6c2484d6fad1c6adbcde9802c34f32b).
- `fwe/`: the word list of Gunnink, Hilde. 2022. A grammar of Fwe. https://doi.org/10.5281/zenodo.6669944.
  Berlin: Language Science Press (book 351), appendix C. Source https://github.com/langsci/351 at commit
  9134466812515305638fb6afa32e757cbb665338 (chapters/appendixC.tex), converted to the same two CLDF tables by
  `scripts/fwe_wordlist_to_cldf.py` (1,941 entries with an English translation; forms as in the book).
- `ulwa/`: the wordlist of Barlow, Russell. 2023. A grammar of Ulwa (Papua New Guinea).
  https://doi.org/10.5281/zenodo.8094859. Berlin: Language Science Press
  (book 372), chapter 17. Source https://github.com/langsci/372 at commit a3e033ada1c0d38f86adcc8d9a6f9be35d5655eb
  (chapters/lexicon.tex), converted by `scripts/ulwa_wordlist_to_cldf.py` (1,306 entries with English; names and places
  left out; forms as in the book).

All six are licensed CC BY 4.0 (`LICENSE` in each folder). The Kalamang, Sanzhi Dargwa, Palula and Teop files are unchanged
copies; the Fwe and Ulwa tables are derived from the books' LaTeX as described.

- `teop/`: Mosel, Ulrike. 2019. A multifunctional Teop-English dictionary. Dictionaria.
  https://dictionaria.clld.org/contributions/teop, release v1.2 (https://doi.org/10.5281/zenodo.5526528,
  zip sha256 6ef142bce56ab217b005f700eb4b87d9cc800ad0243ab4b15e622263456df5e8). Unchanged copies; lookup with
  Kalamang's rules (`igt_dict_mt.published`).
