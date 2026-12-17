# Are Movies Losing Their Staying Power?

Reproduction materials for [Stanichor’s article](https://stanichor.net/movie-staying-power/). The question is whether the early and late phases of search attention have changed for domestic box-office hits. Google Trends measures relative search interest. It cannot tell us whether people remember a movie.

## Start here

- [Results and verification](results/README.md) maps the article to the estimates and charts.
- [Figures](images/blog/) includes the alternate views. [Interactive data](data/modeling/blog_figures/) and the [movie explorer](data/modeling/movie_explorer/catalog.json) also work in a standalone gallery.
- [Sources and refitting](SOURCES.md) describes the sample, original exports, additional inputs and sampler. No network access or private data is needed to replay the published figures after installation.

Run from the repository root. Tested on macOS with Python 3.10.11. Use a separate environment and leave assertions enabled.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python build_viewer.py
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the gallery](http://127.0.0.1:8000/). Stop the server with Ctrl-C. Serve only the generated site directory. No blog checkout, Jekyll, Google login or API key is required.

## Rebuild the figures

The following commands overwrite the generated copies in this checkout. The explorer evaluates 6,000 evenly spaced joint draws per movie. Allow a minute or two. Run the year and peak charts before the sequel charts.

```sh
python plot_blog_figures.py
python preview_sequel.py --blog
python export_movie_explorer.py
python build_viewer.py
python verify.py
```

The three illustrations in the math section use the browser’s SVG and canvas rendering. They are included as PNGs. To regenerate them and exercise the gallery, install Node.js, Google Chrome and Playwright (tested with 1.62.1).

```sh
npm install --no-save --package-lock=false playwright@1.62.1
node export_math.cjs
python build_viewer.py
node test_viewer.cjs
python verify.py --strict
```

The browser tests serve files locally. The math test also checks 601 points on each curve on both scales. Strict verification compares SHA-256 for all 228 assets in [the reference manifest](results/published.json). Without strict mode, PNG differences are reported for inspection because fonts, browser versions and rasterization vary. JSON differences still fail verification. Use the pinned Python versions for exact replay.

The release retains four lossless posterior arrays, split by parameter, so the joint draws can be reused without the original 319 MB sampler file. The weekly input and original summaries are under [refined](data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/). Extra provenance paths in the archived results identify files from the original analyses. Some of those source files are intentionally absent.
