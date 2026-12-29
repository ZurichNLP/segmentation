# Datasets

One folder per corpus, each with an `explore.py` and a generated `explore.md`. Raw data stays on the shared filesystem, never in this repo.

A corpus used by the benchmark also gets a `load.py`: **one clip list, one set of gold annotations, shared by every model.** [`public_dgs_corpus/load.py`](public_dgs_corpus/load.py) and [`signsuisse/load.py`](signsuisse/load.py) are the two so far. [`youtube_sl25/load.py`](youtube_sl25/load.py) does the same for the corpus used for pretraining, which has no notebook here; see [`../experiments/`](../experiments/). Models differ in how they preprocess a pose before it enters the network — that part lives in [`../benchmark/`](../benchmark/) — but never in which clips they see or what they are scored against. [`splits.py`](splits.py) holds `hash_pick`, which picks a fixed number of ids from each group, in hash order, for any loader; the YouTube-SL-25 dev set and the SignSuisse validation set are picked with it. [`poses.py`](poses.py) holds `pose_meta`, which reads a pose file's frame rate and frame count from its header without decoding the body; the Public DGS Corpus loader gives its clip specs with it, the YouTube-SL-25 loader fills its header cache with it, and the adapters of `../experiments/` the frame counts that a loader does not give (SignSuisse's). [`v2023_tag.py`](v2023_tag.py) holds the files of the tag `v2023` that the 2023 scripts read (`v2023_file`, `v2023_model`), and `git_show`, which reads a file of a ref of the repository; `../benchmark/predict_2023.py`, `signsuisse/run_2023_segmentation.py` and the Public DGS Corpus loader import it.

Every function of a `load.py` that takes a split takes the same names, `train`, `validation` and `test`, those of the splits its corpus has, and raises on any other: the Public DGS Corpus has all three, YouTube-SL-25 `train` and `validation` (and `all`, every video), SignSuisse `validation` and `test`; only the TFDS route of the Public DGS Corpus (`iter_clips`) hands the name on unchecked. Upstream's training code calls the validation split `dev`; the adapters of [`../experiments/`](../experiments/) translate its names through one table, `LOADER_SPLITS` of `dataset_adapter.py`.

Every loader gives the clips of a split in one shape, `clip_specs(split, ...)`, without decoding a pose: `id`, `pose_path`, `fps`, and `spans`, `{"sign": [...], "phrase": [...]}`, each span `{"start_time", "end_time"}` in seconds; plus `total_frames` where the loader reads it cheaply (the Public DGS Corpus and YouTube-SL-25, from their header caches; SignSuisse names its pose file without reading it), and `group` where the corpus has one (the SignSuisse annotator). YouTube-SL-25 has no sign spans: its subtitle cues are the phrases. The Public DGS Corpus takes the definition of a phrase too (`phrase`, see `sign_phrase_spans`).

The benchmark needs **per-sign boundaries** and **poses**. The Public DGS Corpus and SignSuisse have both today; every other corpus is missing exactly one thing.

| dataset | language | sign-level gold | poses | status |
|---|---|---|---|---|
| [public_dgs_corpus](public_dgs_corpus/) | DGS | ✅ 350,168 glosses | ✅ 50fps archive + 25fps TFDS | **benchmarked** |
| [ncslgr](ncslgr/) | ASL | ⚠️ 3 files only — 157 utterances, 1,350 glosses | ❌ | needs a DAI account for the remaining XML (published corpus is 1,887 utterances / 11,854 glosses), then pose extraction from the 2,636 local videos |
| [bsl_corpus](bsl_corpus/) | BSL | ✅ subset, 6,879 segments, 6.2 h | ❌ no video | awaiting 239 video files from UCL |
| [signsuisse](signsuisse/) | DSGS | ✅ 500 example sentences, 3,657 signs, one annotator per clip (JV 250, ME 250) | ✅ on the share | zero-shot: validation rows for 100 clips ([`../experiments/`](../experiments/README.md#zero-shot-on-signsuisse-dsgs)); the 400 test clips are kept for the final benchmark |
| [how2sign](how2sign/) | ASL | ❌ sentence-timed only, unreleased | ❌ | no per-sign timings exist; phrase level only |
| [mediapi_skel](mediapi_skel/) | LSF | ❌ none | ✅ skeletons | no glosses at all; phrase/subtitle level only |

The NCSLGR annotation we hold is the sample bundled with the SignStream XML parser's test resources, not corpus data — see `explore.py`'s `XML_DIR`. Enough to check pose quality and the BIO conversion, not to report a number.

## Where the data lives

Outside the repository. Code reads each folder from the paths file (see Locations in [`../README.md`](../README.md)): [`../paths.uzh.yaml`](../paths.uzh.yaml) holds the folders at UZH, and [`../paths.example.yaml`](../paths.example.yaml) says what each folder must contain.

| Key | What | Read by |
|---|---|---|
| `data.public_dgs_corpus.tfds` | TFDS folder with the 25 fps `dgs_corpus` build | `public_dgs_corpus/load.py` (`iter_clips`), `../benchmark/predict_2023.py` |
| `data.public_dgs_corpus.downloads` | download archive of that build: `.pose`, `.eaf`, `.cmdi` | `public_dgs_corpus/load.py`, `public_dgs_corpus/explore.py` |
| `data.youtube_sl25.root` | poses, subtitles and metadata | `youtube_sl25/load.py` |
| `data.youtube_sl25.videos` | the `.mp4` files; optional | `../experiments/plot_segmentation.py` |
| `data.ncslgr.root` | download destination: the videos, the video index and the XML sample | `ncslgr/download.py`, `ncslgr/explore.py` |
| `data.signsuisse.root` | poses, videos, the test metadata, the sign annotation (`example_segmentation/manual/`) and the ELAN files of the 2023 model | `signsuisse/load.py`, `signsuisse/run_2023_segmentation.py`, `signsuisse/explore.py` |
| `data.bsl_corpus.root` | `info.pkl`, the index of Renz et al. (2021) | `bsl_corpus/explore.py` |
| `data.how2sign.root` | the main copy: `video_level/` and `sentence_level/` | `how2sign/explore.py` |
| `data.how2sign.parsign_cache` | pose `.npz` of the parsign project, which owns the folder | `how2sign/explore.py` |
| `data.mediapi_skel.tfds` | TFDS folder with the `mediapi_skel` build | `mediapi_skel/explore.py` |

The notebooks read the paths file too. Each `explore.py` asks for its folders at module level: in its configuration cell, and in `how2sign` and `mediapi_skel`, which have none, in the cell that looks at the server. It finds `paths.py` from the working directory, with the same lines in all six. A folder that is not there stops the notebook in that cell, with an error that names the key. A path in a text cell is an explanation of where the data was when the report was written, not what the code reads.

The main How2Sign folder was not found on the shares on 2026-11-20: `data.how2sign.root` in `paths.uzh.yaml` still names the folder it had, which does not exist now. [`how2sign/explore.md`](how2sign/explore.md) is the report of 2026-08-11 and could not be regenerated. Its code cell shows the two folders as the notebook named them then, and the notebook stops in that cell until the key names a folder that exists.

## Licensing

The free DAI account also unlocks the ASLLRP SignStream 3 corpus, which is a separate dataset and would get its own folder.

Licensing differs per corpus and is recorded in each `explore.md`. Internal research use is fine; a public release is not covered without permission.
