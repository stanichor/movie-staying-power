"""Rebuild overlap calibration for the archived set of accepted Google Trends exports."""
import collections, csv, datetime as dt, hashlib, itertools, json, math, re, unicodedata
from pathlib import Path
import numpy as np

MIN_LINK_INDEX, MIN_LINK_WEEKS, NEW_LINK_INDEX = 5, 6, 10

def norm(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c) and unicodedata.category(c) != "Cf")
    text = re.sub(r"[’']", "", text.replace("&", " and "))
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    romans = {"ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7", "viii": "8", "ix": "9"}
    words = [romans.get(w, w) for w in words]
    return " ".join(words[1:] if words and words[0] == "the" else words)

def component(edges, root):
    neighbors = collections.defaultdict(set)
    for edge in edges:
        neighbors[edge["a"]].add(edge["b"])
        neighbors[edge["b"]].add(edge["a"])
    found, todo = {root}, [root]
    while todo:
        for node in neighbors[todo.pop()] - found:
            found.add(node)
            todo.append(node)
    return found

def fit_scales(edges, root=1):
    connected = component(edges, root)
    names = sorted(connected - {root})
    indices = {n: i for i, n in enumerate(names)}
    used = [e for e in edges if e["a"] in connected and e["b"] in connected]
    if not names:
        return {root: 1.0}, []
    a = np.zeros((len(used), len(names)))
    b = np.array([e["log_ratio"] for e in used])
    base = np.array([e["weight"] for e in used])
    for row, edge in enumerate(used):
        if edge["a"] != root:
            a[row, indices[edge["a"]]] = 1
        if edge["b"] != root:
            a[row, indices[edge["b"]]] = -1
    weights = base.copy()
    for _ in range(8):
        sw = np.sqrt(weights)
        x = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)[0]
        residuals = a @ x - b
        # Robust fitting protects the joint point estimates against inconsistent
        # batches. This floor is a fitting tolerance, not a sampling-noise CI.
        spread = max(.01, 1.4826 * float(np.median(np.abs(residuals - np.median(residuals)))))
        weights = base * np.minimum(1, 1.345 * spread / np.maximum(np.abs(residuals), 1e-12))
    scales = {root: 1.0, **{n: math.exp(float(x[i])) for n, i in indices.items()}}
    diagnostics = [{**e, "log_residual": float(r), "relative_disagreement": math.expm1(abs(float(r)))}
                   for e, r in zip(used, residuals)]
    return scales, diagnostics

def read_weekly(path,labels):
    lines=path.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0]=="Category: All categories",path
    begin=next(i for i,line in enumerate(lines) if line.startswith("Week,"))
    rows=list(csv.reader(lines[begin:]))
    actual=rows[0][1:]
    assert len(actual)==len(labels),(path,actual)
    assert all(a.endswith(": (United States)") and norm(a.removesuffix(": (United States)"))==norm(b)
               for a,b in zip(actual,labels)),(path,actual,labels)
    result={}
    for row in rows[1:]:
        assert len(row)==len(labels)+1,(path,row)
        # Trends may label a week by its start or by an explicit date interval.
        match=re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?: - (\d{4}-\d{2}-\d{2}))?",row[0])
        assert match,(path,row[0])
        date=dt.date.fromisoformat(match[1])
        if match[2]:assert (dt.date.fromisoformat(match[2])-date).days==6
        assert date not in result,path
        assert all(v=="<1" or (v.isdigit() and 0<=int(v)<=100) for v in row[1:]),(path,row)
        result[date]=row[1:]
    order=sorted(result)
    assert order and all((b-a).days==7 for a,b in zip(order,order[1:])),path
    return result

def weighted_median(values,weights):
    order=np.argsort(values)
    cumulative=np.cumsum(np.asarray(weights)[order])
    return float(np.asarray(values)[order][np.searchsorted(cumulative,cumulative[-1]/2)])

def overlap_edge(a,b,ra,rb,only_movies=None,minimum_index=None):
    shared=set(a["movies"])&set(b["movies"])
    if only_movies is not None:shared &= set(only_movies)
    dates=sorted(set(ra)&set(rb))
    logs,weights,points=[],[],[]
    for movie in sorted(shared):
        ia,ib=a["movies"].index(movie),b["movies"].index(movie)
        for date in dates:
            x,y=ra[date][ia],rb[date][ib]
            if not x.isdigit() or not y.isdigit():continue
            x,y=int(x),int(y)
            if min(x,y)<(MIN_LINK_INDEX if minimum_index is None else minimum_index):continue
            logs.append(math.log(y/x))
            weights.append(1/(1/x**2+1/y**2))
            points.append((movie,str(date),x,y))
    if len(logs)<MIN_LINK_WEEKS:
        return None
    value=weighted_median(logs,weights)
    logs,weights=np.array(logs),np.array(weights)
    for _ in range(8):
        residual=logs-value
        spread=max(.01,1.4826*float(np.median(np.abs(residual-np.median(residual)))))
        robust=weights*np.minimum(1,1.345*spread/np.maximum(np.abs(residual),1e-12))
        value=float(np.average(logs,weights=robust))
    # One equation per batch pair, not independent weekly observations or CIs.
    effective_peak=math.sqrt(float(np.quantile(weights,.75)))
    return {"a":a["id"],"b":b["id"],"log_ratio":value,
        "weight":min(1,(effective_peak/50)**2),"overlap_observations":len(points),
        "shared_movies":sorted(set(p[0] for p in points)),
        "first_overlap_week":min(p[1] for p in points),"last_overlap_week":max(p[1] for p in points),
        "within_overlap_median_relative_disagreement":math.expm1(float(np.median(np.abs(logs-value))))}

def decay_graph_edges(jobs,records):
    edges=[]
    for a,b in itertools.combinations(jobs,2):
        minimum=MIN_LINK_INDEX if a["origin"]==b["origin"]=="baseline" else NEW_LINK_INDEX
        e=overlap_edge(a,b,records[a["id"]],records[b["id"]],minimum_index=minimum)
        if e:edges.append(e)
    return edges

def selected_observations(jobs, records, scales, allowed=None):
    selected = collections.defaultdict(dict)
    for job in jobs:
        if job["id"] not in scales or (allowed is not None and job["id"] not in allowed):
            continue
        for i, movie in enumerate(job["movies"]):
            for date, row in records[job["id"]].items():
                candidate = (scales[job["id"]], job["id"], row[i], job["source_file"])
                previous = selected[movie].get(date)
                # Choose source resolution, not the largest observed value.
                if previous is None or candidate[:2] < previous[:2]:
                    selected[movie][date] = candidate
    return selected

def read_exports(folder):
    jobs = json.loads(Path('data/sources/trends.json').read_text())
    records = {}
    for job in jobs:
        path = folder/job['source_file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==job['sha256'],path
        records[job['id']] = read_weekly(path,job['labels'])
    accepted = [j for j in jobs if j['kind'] != 'decay_validation']
    assert len(accepted)==448
    edges = decay_graph_edges(accepted,records)
    scales,_ = fit_scales(edges,root=1)
    for j in accepted:
        np.testing.assert_allclose(scales[j['id']], j['scale'],rtol=1e-8)
    return edges, selected_observations(accepted,records,{j['id']:j['scale'] for j in accepted})

if __name__ == '__main__':
    import sys
    edges, selected = read_exports(Path(sys.argv[1]) if sys.argv[1:] else Path('private'))
    fit = Path('data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined')
    with (fit/'weekly_posterior.csv').open() as stream:
        for row in csv.DictReader(stream):
            scale,job,raw,file = selected[row['movie']][dt.date.fromisoformat(row['week_start'])]
            assert file == row['source_file'] and int(row['source_job'])==job
            if row['observed_positive']=='True':
                np.testing.assert_allclose(float(row['linked_index']),scale*int(raw),rtol=1e-12)
            else:
                assert raw in ('0','<1')
    print('Verified 485 weekly exports, 448 training batches and all retained observations.')
    Path('refits').mkdir(exist_ok=True)
    Path('refits/edges.json').write_text(json.dumps(edges,indent=1)+'\n')
