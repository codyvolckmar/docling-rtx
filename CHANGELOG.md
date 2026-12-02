# Changelog

All notable changes to Docling RTX. Install time on a fresh pod: **about 12 minutes**, mostly downloading CUDA PyTorch and Docling's models. Updating reruns the installer, which reuses everything already downloaded: `cd ~/docling-rtx && git pull && ./docling-setup.sh install`.

## 1.5.1 (2026-12-02): loop guard, driver fix for v2 on vLLM

- **Loop guard for the vision engines.** If the vision model gets stuck repeating itself on a page (the same text 5+ times, a quarter or more of the page), the document is converted again with the standard engine, and the log says which page looped. Before, a fund factsheet's page 2 came out as one sentence pair repeated 65 times, with the rest of the page missing. The fallback runs on the GPU when there's room next to vLLM, otherwise on the CPU.
- **v2 on vLLM now requires a driver newer than 580 (590+).** vLLM's nightly build ships CUDA 13.1+ GPU code, and driver 580 (CUDA 13.0) fails at start with "the provided PTX was compiled with an unsupported toolchain". With `auto`, those drivers get the original 258M on stable vLLM. For v2 on them, use the `local` engine.

## 1.5.0 (2026-12-02): granite-docling v2

- **The vision engines use IBM's new [granite-docling v2](https://huggingface.co/ibm-granite/granite-docling-v2-2b)** (Nov 2026), in 2B or 500M. Per IBM's model card, the text error rate falls from 23.3% (the previous 258M) to 4.2%. It also reads pictures (type, caption and the text inside them), writes formulas in LaTeX, and handles handwriting and non-English pages far better.
- **`VLM_MODEL=auto | v2-2b | v2-500m | 258m`:** at install, or in the menu under Settings. `auto` picks the 2B when it fits (vLLM's GPU share of 11 GB or more; 10 GB of VRAM in-process), else the 500M.
- **`local` engine (in-process):** v2 via Docling 2.156's presets, with stable packages. The installer now requires `docling>=2.156` and `transformers>=5.23`.
- **`vlm` engine (vLLM):** v2 runs on vLLM's nightly build, since no stable vLLM release supports it yet. It's served with the model card's settings: 32K context and MTP speculative decoding. Pods with NVIDIA drivers older than 580 stay on the original 258M with stable vLLM.
- **The converter asks the vLLM server which model it runs** and uses the matching Docling preset. When the chosen model changes, `install` restarts a vLLM that is still running the old one.

## 1.4.5 (2026-12-02): fix blank output with the vlm engine

- **Fixed: the `vlm` engine (granite-docling on vLLM) wrote empty files.** granite-docling's output is made of tags (`<text>`, `<loc_…>`), which are special tokens, and vLLM strips special tokens unless told not to. The converter now asks vLLM to keep them (`skip_special_tokens: false`), as the model card does.
- **A document that comes out completely empty is now reported as failed** (`name.error.json` with the reason) instead of being written as a blank file that looks done.

## 1.4.4 (2026-11-28): Markdown by default

- **New installs write Markdown (`name.md`)** instead of JSON. Markdown is what agents read best: about 8× fewer tokens than JSON, with headings, lists, tables and code intact. JSON (page numbers, exact table cells, positions) is one tick away in the drop-folder menu, or `WATCH_FORMATS="md json"` at install. Existing installs keep the formats they chose.

## 1.4.3 (2026-11-24): new README

- The README leads with the one-liner, the features and a screenshot of the web page; install options are in one table, and the reference material is folded away.
- Web page: the time and results columns no longer wrap.

## 1.4.2 (2026-11-24): status filter

- **Filter the document table by status:** All, Converting, Waiting, Done, Failed and Cancelled chips with live counts. Empty ones are greyed out, and the choice is kept across reloads.

## 1.4.1 (2026-11-24): folder uploads

- **Upload whole folders.** Drag a folder onto the page, or use **choose a folder**. Every file inside is uploaded with its subfolders, and the outbox mirrors the layout. Before, a dropped folder failed with "Upload failed: <folder> (0)".
- Files Docling can't read (for example `.mobi`) are skipped before upload, and listed in one summary instead of an error per file. Hidden files (`.DS_Store`) are ignored.
- One progress line for the batch ("Uploading 3 of 12: ..."), then a summary of uploaded, skipped and failed files.
- The server checks every part of an uploaded path, rejects anything that would land outside the inbox, and accepts only formats Docling reads.
- Pages and time are shown per file, even when two folders contain files with the same name.

## 1.4.0 (2026-11-24): public link

- **Cloudflare quick tunnel, on by default.** When the web page launches, `cloudflared` gives it a public `https://<random>.trycloudflare.com` address. You need no Cloudflare account and no open port on the pod. Anyone with the link and its key can use the page. Without the key it answers 403, and the key is now required even from localhost. The page shows the current link with a **copy** button, since the address changes when the tunnel restarts. `docling-rtx web url` prints it too.
- `docling-rtx web tunnel on|off|logs`. The Settings menu has three access modes: public link (tunnel), SSH tunnel only, or a direct `http://IP:PORT` link with a key.
- Uploads over 100 MB are stopped with an explanation when you use the tunnel, because that is Cloudflare's per-request limit. Copy big files into the inbox instead.
- The tunnel runs as the `docling-tunnel` service, or as a background process on pods without systemd. It restarts if it crashes and comes back at login, like the other services.

## 1.3.0 (2026-11-24): code review fixes, faster setup

Setup
- **vLLM installs on first use**, not by default: `docling-rtx start`, choosing the `vlm` engine in menu 3, or `WITH_VLM=1` at install. This saves ~12 GB and several minutes when you only use the standard engine.
- NVIDIA drivers 525–559, common on rented pods (535/550), use the CUDA 12.6 build instead of aborting the install.
- apt is skipped when its packages are already present.
- A warm-up conversion at the end of the install downloads Docling's models, so the first document starts right away.
- vLLM's GPU share is 0.85 when the drop folder uses the vlm engine, and 0.5 when it shares the card with the standard pipeline.

Robustness on rented pods
- **Without systemd:** a service that can't start is reported instead of shown as UP, for example a web page whose port Jupyter already holds. A service you stopped stays stopped, and autostart at login takes a lock, so two terminals opening together start one converter, not two.
- Changing the vLLM port or memory in Settings restarts the running vLLM, never a second one.
- RunPod: the public port comes from `RUNPOD_TCP_PORT_<port>`, and the HTTPS proxy link is offered.
- Local traffic never goes through an `http_proxy`.

Web page and converter
- Uploads and retries start at once: the page tells the converter the file is ready. Upload to JSON takes 0.1–0.9 s instead of 5–10 s, and the inbox scan runs every 2 s instead of 5 s.
- File names with `#`, `?`, `&`, `'`, `+` or accents work for download, cancel, retry and remove.
- A cancel that lands as a document finishes can no longer leave the next document empty.
- Downloads and "Download all (.zip)" are streamed instead of held in memory.

## 1.2.0 (2026-11-24): easy mode

- **One-line installer:** `curl -fsSL https://raw.githubusercontent.com/codyvolckmar/docling-rtx/main/install.sh | bash`.
- **Web page:** drag & drop upload, live page-by-page progress with time left, downloads, a zip of all results, and plain-English errors with **retry**.
- **Cancel** a running document (it stops within seconds and the models stay loaded) or a waiting one.
- **Clear finished** and per-row remove: the originals move to `~/docling/archive/`, and the JSON stays in the outbox.
- A live **CPU / RAM / GPU / VRAM** widget, measured against the container's own limits on pods, plus a "converter on GPU / CPU" badge.
- The **`docling-rtx`** command (menu, `status`, `howto`, `web`, `watch`, ...), also linked into `/usr/local/bin` when installed as root.
- **Web port** at install (`WEB_PORT=... WEB_PUBLIC=1`) or later (`docling-rtx web port <port> [public port]`). On Vast.ai the public port mapping is detected.
- Services restart if they crash and come back at login on pods without systemd.
- Logo, in the page header and as the tab icon.
- Fixes: the menu installs `whiptail` itself on minimal images. vLLM uses uv's own Python, which includes `Python.h`. vLLM is sized to the card (the 6 GB GTX 1660 Ti failed to start). The PyTorch CUDA build is pinned. The VLM badge follows a changed vLLM port.

## 1.1.0 (2026-11-24): drop folder

- `~/docling/inbox` → `~/docling/outbox`: every file put in the inbox becomes structured JSON (a DoclingDocument), written atomically, or `name.error.json` with the reason. Changed files are converted again, and failures aren't retried in a loop.
- Every format Docling reads: PDF, Word, Excel, PowerPoint, CSV, HTML, Markdown, images, EPUB, email, LaTeX and more.
- The `docling-watch` service, and a drop-folder menu (folders, output formats, engine).

## 1.0.0 (2026-11-24): first version

- Forked from [Summon](https://github.com/codyvolckmar/summon): a whiptail menu that installs Docling on CUDA PyTorch, plus granite-docling-258M on vLLM, following Docling's RTX guide.
- `convert.py` (`docling-convert`): batch conversion of files, folders and URLs with three engines (standard, vlm, local).
- `GUIDE.md`: how to process documents.
