"""Build a static gallery from the published chart scripts and generated data."""
import shutil
from pathlib import Path
root = Path(__file__).resolve().parent
viewer = root/'viewer'
out = root/'site'
assets = out/'assets'
shutil.copytree(viewer/'assets', assets, dirs_exist_ok=True)
base = root/'data/modeling'
images = assets/'images/movie-staying-power'
images.mkdir(parents=True, exist_ok=True)
for p in (root/'images/blog').glob('*.png'):
    shutil.copyfile(p, images/p.name)
shutil.copyfile(root/'images/movie_explorer/frozen.png',images/'frozen-explorer.png')
data = assets/'data/movie-staying-power'
data.mkdir(parents=True, exist_ok=True)
shutil.copyfile(base/'movie_explorer/catalog.json',data/'catalog.json')
shutil.copytree(base/'movie_explorer/movies',data/'movies',dirs_exist_ok=True)
page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Are Movies Losing Their Staying Power? · Figures</title>
<style>body{font:16px/1.5 system-ui,sans-serif;color:#202b35;margin:1rem auto;padding:0 1rem;max-width:920px}img{max-width:100%;height:auto}*{box-sizing:border-box}</style>''']
for style in sorted((assets/'css').glob('*.css')):
    page.append(f'<link rel="stylesheet" href="/assets/css/{style.name}">')
page.append('<main class="site-content"><article class="post-content"><h1>Are Movies Losing Their Staying Power?</h1><p>Stanichor · Dec 2026 · Source: Google Trends, U.S. web searches</p>')
for name in ('decay-by-year','peak-rank','peak-decay','bma','sequels'):
    payload = (base/'blog_figures'/('movie_'+name.replace('-','_')+'.json')).read_text()
    attr = {'peak-rank':'data-log="/assets/images/movie-staying-power/peak_rank_log.png"',
            'sequels':'data-unadjusted="/assets/images/movie-staying-power/original_sequel_pairs_unadjusted.png"'}.get(name,'')
    page.append(f'<script type="application/json" id="movie-{name}" {attr}>'+payload.replace('</','<\\/')+'</script>')
cards = (viewer/'cards.html').read_text().split('</p>')[:-1]
assert len(cards) == 10
page += ['<div class="movie-math">',*(card+'</p>' for card in cards[:2]),(viewer/'demo.html').read_text(),'</div>',
         *(card+'</p>' for card in cards[2:8]),(viewer/'explorer.html').read_text(),*(card+'</p>' for card in cards[8:])]
for script in ['chart-data','movie-decay-demo','movie-decay-by-year','movie-peak-rank','movie-peak-decay','movie-bma','movie-staying-power','movie-sequels']:
    page.append(f'<script defer src="/assets/js/{script}.js"></script>')
(out/'index.html').write_text('\n'.join(page+['</article></main></html>']))
