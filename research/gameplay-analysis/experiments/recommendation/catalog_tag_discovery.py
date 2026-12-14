"""Full-vocabulary CLIP tag discovery and leave-one-tag-out recovery.
Original catalogs, models and historical experiments are read-only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL = 'openai/clip-vit-base-patch32'
CATALOG = ROOT / 'artifacts/catalog/cleaned_games.csv'
PROFILES = ROOT / 'artifacts/profiles/batch_iteration_03_verified/inference_profiles.csv'
# A deliberately conservative initial evaluation subset, not a calibrated taxonomy.
VISUAL = {'2D', '3D', '2.5D', 'First-Person', 'Third Person', 'FPS', 'Shooter', 'Third-Person Shooter', 'Top-Down Shooter', 'Side Scroller', 'Top-Down', 'Isometric', 'Pixel Graphics', 'Platformer', '2D Platformer', '3D Platformer', 'Combat', 'Racing', 'Driving', 'Card Game', 'Cartoon', 'Cartoony', 'Hand-drawn', 'Realistic', 'Stylized', 'Zombies', 'Robots', 'Military', 'Fantasy', 'Sci-fi', 'Bullet Hell', "Shoot 'Em Up", 'Inventory Management'}
DESCRIPTIONS = {'Shooter': 'aiming and firing weapons at enemies or targets', 'FPS': 'first-person gameplay aiming and firing guns from the player viewpoint', 'First-Person': 'gameplay viewed through the eyes of the controlled character', 'Third Person': 'an external camera following a controllable character in three dimensions', 'Third-Person Shooter': 'a visible player character aiming and firing weapons from an external camera', 'Pixel Graphics': 'deliberately pixelated sprites and tiles', 'Combat': 'an active battle against enemies', 'Platformer': 'a character jumping between platforms', 'Side Scroller': 'a side view of a character moving through a level', 'Inventory Management': 'an interface for managing items and equipment'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(value):
    return {t.strip() for t in value.split(',') if t.strip()}


def load(catalog, profiles):
    c = pd.read_csv(catalog, dtype=str, keep_default_na=False)
    p = pd.read_csv(profiles, dtype=str, keep_default_na=False)
    for d, key in [(c, 'steam_app_id'), (p, 'game_id')]:
        if d.empty or d[key].eq('').any() or d[key].duplicated().any():
            raise ValueError(f'Invalid {key}')
    mapped = p.loc[p.steam_app_id.ne(''), 'steam_app_id']
    if mapped.duplicated().any():
        raise ValueError('Duplicate mapped app IDs')
    vocab = sorted(set().union(*c.tags.map(tokens)), key=str.casefold)
    if not vocab:
        raise ValueError('Empty tag vocabulary')
    x = p[[f'embedding_{i:03d}' for i in range(512)]].to_numpy(float)
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or np.any(norms > 1.005) or np.any(norms < 1e-10):
        raise ValueError('Expected means of unit-normalized CLIP embeddings')
    return c, p, vocab, x


def prompts(tag):
    return [f'a gameplay screenshot from a video game tagged {tag}',
            'a video game screenshot showing ' + DESCRIPTIONS.get(tag, f'{tag} gameplay')]


def encode(vocab, batch, revision):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(MODEL, revision=revision).eval().to('cpu')
    proc = CLIPProcessor.from_pretrained(MODEL, revision=revision)
    texts = [s for t in vocab for s in prompts(t)]
    chunks = []
    for i in range(0, len(texts), batch):
        inputs = proc(text=texts[i:i+batch], images=Image.new('RGB', (224, 224)), return_tensors='pt', padding=True)
        with torch.inference_mode():
            chunks.append(model(**inputs).text_embeds.float().cpu().numpy())
        print(f'Text prompts: {min(i+batch,len(texts))}/{len(texts)}', flush=True)
    t = np.concatenate(chunks).astype(float)
    if t.shape != (2*len(vocab), 512) or not np.isfinite(t).all() or not np.allclose(np.linalg.norm(t, axis=1), 1, atol=.005):
        raise ValueError('Invalid normalized text embeddings')
    return t.reshape(len(vocab), 2, 512).mean(axis=1), getattr(model.config, '_commit_hash', None)


def visual_scores(x, t):
    # No renormalization of either mean: mean of frame/prompt cosine scores.
    return x @ t.T


def evaluate(c, p, vocab, scores=None):
    index = {tag: i for i, tag in enumerate(vocab)}
    y = np.zeros((len(c), len(vocab)), dtype=np.int64)
    for i, s in enumerate(c.tags):
        y[i, [index[t] for t in tokens(s)]] = 1
    ids = {s: i for i, s in enumerate(c.steam_app_id)}
    # Hold all evaluated games out of metadata training, not only the query.
    held = {ids[a] for a in p.steam_app_id if a in ids}
    train = y[[i for i in range(len(c)) if i not in held]]
    counts = train.sum(axis=0)
    co = train.T @ train
    rows = []
    for i, r in p.iterrows():
        if r.steam_app_id not in ids:
            continue
        known = y[ids[r.steam_app_id]].astype(bool)
        for target in np.flatnonzero(known):
            context = known.copy(); context[target] = False
            # Other known tags are excluded from the candidate ranking.
            candidates = ~context
            popularity = counts.astype(float)
            conditional = ((co[:, context] + 1) / (counts[context] + 2)).mean(axis=1) if context.any() else popularity
            methods = {'popularity': popularity, 'cooccurrence': conditional}
            if scores is not None:
                methods['clip'] = scores[i]
            for method, value in methods.items():
                # Midrank avoids giving arbitrary vocabulary order credit for ties.
                rank = 1 + np.sum(value[candidates] > value[target]) + (np.sum(value[candidates] == value[target]) - 1) / 2
                rows.append(dict(game_id=r.game_id, tag=vocab[target], visual_subset=vocab[target] in VISUAL,
                                 method=method, rank=float(rank), reciprocal_rank=1/float(rank), hit_at_5=float(rank<=5), hit_at_10=float(rank<=10)))
    return pd.DataFrame(rows, columns=['game_id','tag','visual_subset','method','rank','reciprocal_rank','hit_at_5','hit_at_10'])


def summary(rows):
    parts = []
    for scope, data in [('all', rows), ('visual_subset', rows[rows.visual_subset])]:
        for method, d in data.groupby('method'):
            per_game = d.groupby('game_id')[['reciprocal_rank','hit_at_5','hit_at_10']].mean()
            parts.append(dict(scope=scope, method=method, games=len(per_game), withheld_tags=len(d), **per_game.mean().to_dict()))
    return pd.DataFrame(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--catalog', type=Path, default=CATALOG)
    ap.add_argument('--profiles', type=Path, default=PROFILES)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--revision', default='main')
    ap.add_argument('--metadata-only', action='store_true')
    args = ap.parse_args()
    if args.output.exists() or args.batch_size < 1:
        ap.error('Use a fresh output directory and positive batch size')
    c, p, vocab, x = load(args.catalog, args.profiles)
    scores = None; revision = None
    print(f'{len(c)} catalog games, {len(vocab)} tags, {len(p)} visual profiles', flush=True)
    if not args.metadata_only:
        t, revision = encode(vocab, args.batch_size, args.revision)
        scores = visual_scores(x, t)
    rows = evaluate(c, p, vocab, scores)
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame([dict(tag=tag, prompt_a=prompts(tag)[0], prompt_b=prompts(tag)[1], visual_subset=tag in VISUAL) for tag in vocab]).to_csv(args.output/'vocabulary.csv', index=False)
    rows.to_csv(args.output/'withheld_tags.csv', index=False)
    result = summary(rows)
    result.to_csv(args.output/'summary.csv', index=False)
    if scores is not None:
        cat = {r.steam_app_id: tokens(r.tags) for r in c.itertuples()}
        predictions = []
        for i, r in p.iterrows():
            for j, tag in enumerate(vocab):
                known = cat.get(r.steam_app_id)
                predictions.append(dict(game_id=r.game_id, steam_app_id=r.steam_app_id, tag=tag, score=float(scores[i,j]), visual_subset=tag in VISUAL,
                    metadata_status='unmapped' if known is None or not known else 'existing' if tag in known else 'unlisted'))
        full = pd.DataFrame(predictions).sort_values(['game_id','score','tag'], ascending=[True,False,True])
        full.to_csv(args.output/'all_tag_scores.csv', index=False)
        full[(full.metadata_status=='unlisted') & full.visual_subset].assign(decision='', evidence='').to_csv(args.output/'review_candidates.csv', index=False)
        np.savez_compressed(args.output/'text_embeddings.npz', tags=np.array(vocab), mean_text=t)
    (args.output/'run.json').write_text(json.dumps(dict(model=MODEL, resolved_revision=revision, requested_revision=args.revision,
        catalog_sha256=sha(args.catalog), profiles_sha256=sha(args.profiles), script_sha256=sha(Path(__file__)), catalog_games=len(c), tags=len(vocab), profiles=len(p),
        metadata_only=args.metadata_only, scope='exploratory historical mean profiles; withheld tags are metadata positives, unlisted tags are unknown', aggregation='mean frame cosine, mean of two text prompts', metadata_training='excludes all mapped query games'), indent=2), encoding='utf-8')
    print(result.to_string(index=False), '\nSaved:', args.output.resolve())


if __name__ == '__main__':
    main()
