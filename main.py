"""
=============================================================
  MUSIC RECOMMENDATION SYSTEM
  Task 6 — Advanced Project
=============================================================
  This system uses TWO types of recommendation techniques:

  1. CONTENT-BASED FILTERING
     → Recommends songs similar to a given song based on
       the song's lyrics (using TF-IDF + Cosine Similarity)

  2. COLLABORATIVE FILTERING (User-Based KNN)
     → Recommends songs based on what similar users liked
       (using K-Nearest Neighbors on a user-song play matrix)

  Dataset: 57,650 songs with artist, title, and lyrics
"""

# ─────────────────────────────────────────
# STEP 1: Import Libraries
# ─────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import csr_matrix

os.makedirs("outputs", exist_ok=True)

print("✅ Libraries imported!")
print("=" * 60)


# ─────────────────────────────────────────
# STEP 2: Load & Explore the Dataset
# ─────────────────────────────────────────
print("\n📥 Loading dataset...")

DATA_PATH = os.path.join(os.path.dirname(__file__), 'songdata.csv')
if not os.path.isfile(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

print(f"   Total songs     : {len(df):,}")
print(f"   Total artists   : {df['artist'].nunique():,}")
print(f"   Columns         : {df.columns.tolist()}")
print(f"\n   Sample data:")
print(df[['artist', 'song']].head(8).to_string(index=False))

# ─────────────────────────────────────────
# STEP 3: Data Preprocessing & EDA
# ─────────────────────────────────────────
print("\n⚙️  Preprocessing data...")

# Drop duplicates
df = df.drop_duplicates(subset=['artist', 'song'])
print(f"   After removing duplicates: {len(df):,} songs")

# Clean text: lowercase, remove extra whitespace
df['text'] = df['text'].fillna('').str.lower().str.replace(r'\s+', ' ', regex=True)
df['song_artist'] = df['song'] + ' — ' + df['artist']

# Use a sample for speed (full 57k is slow for TF-IDF in demo)
# Using top artists with most songs
top_artists = df['artist'].value_counts().head(100).index
df_sample = df[df['artist'].isin(top_artists)].copy().reset_index(drop=True)
print(f"   Working sample  : {len(df_sample):,} songs from top 100 artists")

# ── EDA Plot 1: Top Artists by Song Count ──────────────────
print("\n📊 Generating EDA charts...")

top20 = df['artist'].value_counts().head(20)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Music Dataset — Exploratory Data Analysis', fontsize=15, fontweight='bold')

axes[0].barh(top20.index[::-1], top20.values[::-1], color='steelblue', edgecolor='white')
axes[0].set_title('Top 20 Artists by Number of Songs', fontweight='bold')
axes[0].set_xlabel('Number of Songs')
for i, v in enumerate(top20.values[::-1]):
    axes[0].text(v + 0.3, i, str(v), va='center', fontsize=8)

# Song count distribution
song_counts = df['artist'].value_counts()
axes[1].hist(song_counts.values, bins=30, color='coral', edgecolor='white')
axes[1].set_title('Distribution of Songs per Artist', fontweight='bold')
axes[1].set_xlabel('Number of Songs')
axes[1].set_ylabel('Number of Artists')
axes[1].axvline(song_counts.median(), color='navy', linestyle='--', label=f'Median: {song_counts.median():.0f}')
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/01_eda_analysis.png", dpi=100, bbox_inches='tight')
plt.close()
print("   Saved → outputs/01_eda_analysis.png")


# ═══════════════════════════════════════════════════════════
#  PART A: CONTENT-BASED FILTERING
#  "If you liked song X, here are songs with similar LYRICS"
# ═══════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  PART A: CONTENT-BASED RECOMMENDATION SYSTEM")
print("="*60)

# ─────────────────────────────────────────
# STEP 4: TF-IDF Vectorization
# ─────────────────────────────────────────
# TF-IDF = Term Frequency–Inverse Document Frequency
# It turns song lyrics into numbers so we can compare them mathematically.
# Words that appear in many songs (like "love") get lower scores;
# unique/distinctive words get higher scores.

print("\n🔢 Building TF-IDF matrix from song lyrics...")

tfidf = TfidfVectorizer(
    analyzer='word',
    stop_words='english',   # Remove common words like "the", "and"
    max_features=5000,       # Use top 5000 most informative words
    ngram_range=(1, 2),      # Consider single words AND word pairs
    min_df=2                 # Ignore words appearing in < 2 songs
)

tfidf_matrix = tfidf.fit_transform(df_sample['text'])
print(f"   TF-IDF matrix shape : {tfidf_matrix.shape}")
print(f"   (rows=songs, cols=word features)")


# ─────────────────────────────────────────
# STEP 5: Cosine Similarity
# ─────────────────────────────────────────
# Cosine similarity measures how "similar" two songs are.
# Score of 1.0 = identical, 0.0 = completely different.
# We compute similarity between ALL pairs of songs.

print("\n📐 Computing cosine similarity between songs...")
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
print(f"   Similarity matrix shape : {cosine_sim.shape}")

# Build a reverse lookup: song title → index
song_indices = pd.Series(df_sample.index, index=df_sample['song_artist']).drop_duplicates()


# ─────────────────────────────────────────
# STEP 6: Content-Based Recommendation Function
# ─────────────────────────────────────────
def content_based_recommend(song_title, artist_name=None, n=10):
    """
    Given a song title (and optionally artist), returns N similar songs
    based on lyrical content using cosine similarity.
    """
    # Build a search key
    if artist_name:
        search_key = f"{song_title} — {artist_name}"
    else:
        search_key = song_title

    # Fuzzy match: find closest song title
    best_match = None
    best_score = 0
    for key in song_indices.index:
        # Simple string overlap score
        s1 = set(search_key.lower().split())
        s2 = set(key.lower().split())
        score = len(s1 & s2) / (len(s1 | s2) + 1e-9)
        if score > best_score:
            best_score = score
            best_match = key

    if best_match is None or best_score < 0.1:
        return None, f"Could not find '{search_key}' in dataset."

    idx = song_indices[best_match]
    # Get pairwise similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    # Sort by similarity (highest first), skip the song itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:n]

    # Get song details
    results = []
    for song_idx, score in sim_scores:
        row = df_sample.iloc[song_idx]
        results.append({
            'Rank': len(results) + 1,
            'Song': row['song'],
            'Artist': row['artist'],
            'Similarity Score': round(score, 4)
        })

    return pd.DataFrame(results), best_match


# ─────────────────────────────────────────
# STEP 7: Test Content-Based System
# ─────────────────────────────────────────
print("\n🎵 Testing Content-Based Recommendations...")
print("-" * 55)

test_songs = [
    ("Waterloo", "ABBA"),
    ("Rolling in the Deep", "Adele"),
    ("I Don't Want to Miss a Thing", "Aerosmith"),
]

all_cb_results = {}
for song, artist in test_songs:
    recs, matched = content_based_recommend(song, artist, n=8)
    print(f"\n  Input  : '{song}' by {artist}")
    print(f"  Matched: {matched}")
    if recs is not None:
        print(recs.to_string(index=False))
        all_cb_results[f"{song} — {artist}"] = recs
    else:
        print(f"  ⚠️  {matched}")


# ─────────────────────────────────────────
# STEP 8: Visualise Content-Based Results
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Content-Based Recommendations — Similarity Scores', fontsize=14, fontweight='bold')

colors = ['#2196F3', '#E91E63', '#FF9800']
for ax, (title, recs), color in zip(axes, all_cb_results.items(), colors):
    if recs is not None and len(recs) > 0:
        labels = [f"{r['Song'][:20]}\n({r['Artist'][:12]})" for _, r in recs.iterrows()]
        ax.barh(labels[::-1], recs['Similarity Score'][::-1], color=color, edgecolor='white', alpha=0.85)
        ax.set_title(f"Similar to:\n{title[:35]}", fontweight='bold', fontsize=9)
        ax.set_xlabel('Cosine Similarity Score')
        ax.set_xlim(0, max(recs['Similarity Score'].max() * 1.2, 0.1))
        ax.tick_params(axis='y', labelsize=7)

plt.tight_layout()
plt.savefig("outputs/02_content_based_results.png", dpi=100, bbox_inches='tight')
plt.close()
print("\n   Saved → outputs/02_content_based_results.png")


# ═══════════════════════════════════════════════════════════
#  PART B: COLLABORATIVE FILTERING (User-Based KNN)
#  "Users who liked what you liked also liked these songs"
# ═══════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  PART B: COLLABORATIVE FILTERING (KNN)")
print("="*60)

# ─────────────────────────────────────────
# STEP 9: Simulate User-Song Play History
# ─────────────────────────────────────────
# Real collaborative filtering needs user play data.
# We simulate realistic user listening history from our song dataset.

print("\n🎲 Simulating user listening history...")

np.random.seed(42)

N_USERS  = 500    # number of simulated users
N_SONGS  = 300    # songs in the collaborative pool

# Pick popular songs from multiple genres/artists
collab_songs = df_sample.groupby('artist').first().reset_index()[['artist', 'song']].head(N_SONGS).copy()
collab_songs = collab_songs.reset_index(drop=True)
collab_songs['song_id'] = collab_songs.index

print(f"   Users  : {N_USERS}")
print(f"   Songs  : {len(collab_songs)}")

# Build sparse user-song play matrix
# Each user listens to a random subset of songs with play counts 1-5
rows, cols, data_vals = [], [], []
for user_id in range(N_USERS):
    # Each user likes 10–40 songs
    n_liked = np.random.randint(10, 41)
    liked_songs = np.random.choice(len(collab_songs), size=n_liked, replace=False)
    for song_id in liked_songs:
        rows.append(user_id)
        cols.append(song_id)
        data_vals.append(np.random.randint(1, 6))  # play count 1-5

user_song_matrix = csr_matrix((data_vals, (rows, cols)), shape=(N_USERS, len(collab_songs)))
print(f"   User-Song matrix: {user_song_matrix.shape}")
print(f"   Sparsity: {100 * (1 - user_song_matrix.nnz / (N_USERS * len(collab_songs))):.1f}% sparse")


# ─────────────────────────────────────────
# STEP 10: KNN Collaborative Filter
# ─────────────────────────────────────────
# How it works:
# → Transpose the matrix → now each SONG is a vector of user play counts
# → Find K songs most similar to the query song
# → Those are the recommendations

print("\n🤝 Building KNN Collaborative Filter...")

# Transpose: songs × users (each song is now described by who played it)
song_user_matrix = user_song_matrix.T.tocsr()

knn_model = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=11,    # find 11 so we can skip the query itself
    n_jobs=-1
)
knn_model.fit(song_user_matrix)
print("   KNN model trained!")

# Mapping helpers
song_id_to_info = collab_songs.set_index('song_id')[['song', 'artist']].to_dict('index')
song_name_to_id = {f"{r['song']} — {r['artist']}": i for i, r in collab_songs.iterrows()}


def collaborative_recommend(query_song_name, n=10):
    """
    Given a song name (from the collaborative pool),
    find the N most similar songs using KNN on user play history.
    """
    # Find best match
    best_match = None
    best_score = 0
    for key in song_name_to_id:
        s1 = set(query_song_name.lower().split())
        s2 = set(key.lower().split())
        score = len(s1 & s2) / (len(s1 | s2) + 1e-9)
        if score > best_score:
            best_score = score
            best_match = key

    if best_match is None or best_score < 0.05:
        return None, f"Song not found in collaborative pool: {query_song_name}"

    song_id = song_name_to_id[best_match]
    distances, indices = knn_model.kneighbors(
        song_user_matrix[song_id], n_neighbors=n + 1
    )

    results = []
    for dist, idx in zip(distances.flatten()[1:], indices.flatten()[1:]):
        info = song_id_to_info[idx]
        results.append({
            'Rank': len(results) + 1,
            'Song': info['song'],
            'Artist': info['artist'],
            'Similarity (cosine)': round(1 - dist, 4)
        })

    return pd.DataFrame(results), best_match


# ─────────────────────────────────────────
# STEP 11: Test Collaborative System
# ─────────────────────────────────────────
print("\n🎵 Testing Collaborative Filtering Recommendations...")
print("-" * 55)

# Use songs from our collab pool
cf_test_songs = collab_songs['song'].tolist()[:3]
all_cf_results = {}

for song in cf_test_songs:
    artist = collab_songs[collab_songs['song'] == song]['artist'].values[0]
    query  = f"{song} — {artist}"
    recs, matched = collaborative_recommend(query, n=8)
    print(f"\n  Input  : '{song}' by {artist}")
    print(f"  Matched: {matched}")
    if recs is not None:
        print(recs.to_string(index=False))
        all_cf_results[f"{song}"] = recs
    else:
        print(f"  ⚠️  {matched}")


# ─────────────────────────────────────────
# STEP 12: Visualise Collaborative Results
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, min(3, len(all_cf_results)), figsize=(18, 6))
if len(all_cf_results) == 1:
    axes = [axes]
fig.suptitle('Collaborative Filtering Recommendations — KNN Similarity', fontsize=14, fontweight='bold')

cf_colors = ['#4CAF50', '#9C27B0', '#FF5722']
for ax, (title, recs), color in zip(axes, all_cf_results.items(), cf_colors):
    if recs is not None and len(recs) > 0:
        labels = [f"{r['Song'][:20]}\n({r['Artist'][:12]})" for _, r in recs.iterrows()]
        ax.barh(labels[::-1], recs['Similarity (cosine)'][::-1], color=color, edgecolor='white', alpha=0.85)
        ax.set_title(f"Users who liked:\n'{title[:30]}'", fontweight='bold', fontsize=9)
        ax.set_xlabel('Cosine Similarity (User Behaviour)')
        ax.set_xlim(0, 1.1)
        ax.tick_params(axis='y', labelsize=7)

plt.tight_layout()
plt.savefig("outputs/03_collaborative_results.png", dpi=100, bbox_inches='tight')
plt.close()
print("\n   Saved → outputs/03_collaborative_results.png")


# ═══════════════════════════════════════════════════════════
#  PART C: HYBRID SYSTEM
#  Combines BOTH methods for better recommendations
# ═══════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  PART C: HYBRID RECOMMENDATION SYSTEM")
print("="*60)

def hybrid_recommend(song_title, artist_name, n=10, content_weight=0.6, collab_weight=0.4):
    """
    Combines content-based and collaborative scores.
    content_weight + collab_weight should equal 1.0
    """
    results = {}

    # Get content-based recommendations
    cb_recs, cb_matched = content_based_recommend(song_title, artist_name, n=20)
    if cb_recs is not None:
        for _, row in cb_recs.iterrows():
            key = f"{row['Song']} — {row['Artist']}"
            results[key] = {
                'Song': row['Song'],
                'Artist': row['Artist'],
                'content_score': row['Similarity Score'],
                'collab_score': 0.0
            }

    # Get collaborative recommendations
    cf_query = f"{song_title} — {artist_name}"
    cf_recs, cf_matched = collaborative_recommend(cf_query, n=20)
    if cf_recs is not None:
        for _, row in cf_recs.iterrows():
            key = f"{row['Song']} — {row['Artist']}"
            if key in results:
                results[key]['collab_score'] = row['Similarity (cosine)']
            else:
                results[key] = {
                    'Song': row['Song'],
                    'Artist': row['Artist'],
                    'content_score': 0.0,
                    'collab_score': row['Similarity (cosine)']
                }

    if not results:
        return None

    # Compute weighted hybrid score
    rows_list = []
    for key, vals in results.items():
        hybrid_score = (content_weight * vals['content_score'] +
                        collab_weight  * vals['collab_score'])
        rows_list.append({
            'Song'           : vals['Song'],
            'Artist'         : vals['Artist'],
            'Content Score'  : round(vals['content_score'], 4),
            'Collab Score'   : round(vals['collab_score'], 4),
            'Hybrid Score'   : round(hybrid_score, 4)
        })

    hybrid_df = pd.DataFrame(rows_list).sort_values('Hybrid Score', ascending=False).head(n)
    hybrid_df['Rank'] = range(1, len(hybrid_df) + 1)
    return hybrid_df[['Rank', 'Song', 'Artist', 'Content Score', 'Collab Score', 'Hybrid Score']]


print("\n🎵 Testing Hybrid Recommendations...")
print("-" * 55)

hybrid_test = [("Waterloo", "ABBA"), ("Rolling in the Deep", "Adele")]
all_hybrid = {}

for song, artist in hybrid_test:
    hybrid_recs = hybrid_recommend(song, artist, n=8)
    print(f"\n  Hybrid recs for '{song}' by {artist}:")
    if hybrid_recs is not None:
        print(hybrid_recs.to_string(index=False))
        all_hybrid[f"{song}"] = hybrid_recs
    else:
        print("  No results found.")


# ─────────────────────────────────────────
# STEP 13: Visualise Hybrid Score Breakdown
# ─────────────────────────────────────────
for song_title, h_recs in all_hybrid.items():
    if h_recs is None or len(h_recs) == 0:
        continue

    fig, ax = plt.subplots(figsize=(12, 6))
    labels  = [f"{r['Song'][:22]}\n({r['Artist'][:14]})" for _, r in h_recs.iterrows()]
    x       = np.arange(len(labels))
    width   = 0.28

    bars1 = ax.bar(x - width, h_recs['Content Score'], width, label='Content Score', color='#2196F3', alpha=0.85)
    bars2 = ax.bar(x,         h_recs['Collab Score'],  width, label='Collab Score',  color='#4CAF50', alpha=0.85)
    bars3 = ax.bar(x + width, h_recs['Hybrid Score'],  width, label='Hybrid Score',  color='#FF5722', alpha=0.85)

    ax.set_title(f"Hybrid Recommendation Breakdown — '{song_title}'", fontweight='bold', fontsize=13)
    ax.set_ylabel('Score')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=15, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    safe_name = song_title.replace(' ', '_').replace('/', '_')
    plt.tight_layout()
    plt.savefig(f"outputs/04_hybrid_{safe_name}.png", dpi=100, bbox_inches='tight')
    plt.close()
    print(f"\n   Saved → outputs/04_hybrid_{safe_name}.png")


# ─────────────────────────────────────────
# STEP 14: System Comparison Chart
# ─────────────────────────────────────────
print("\n📊 Generating system comparison chart...")

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('#f8f9fa')
ax.set_facecolor('#f8f9fa')

categories = ['Personalised\nto User', 'Handles New\nSongs', 'No User\nData Needed',
              'Diversity of\nRecs', 'Handles Cold\nStart']
content_scores  = [2, 5, 5, 3, 4]  # out of 5
collab_scores   = [5, 2, 2, 4, 2]
hybrid_scores   = [4, 4, 3, 5, 3]

x = np.arange(len(categories))
w = 0.25
ax.bar(x - w,  content_scores, w, label='Content-Based', color='#2196F3', alpha=0.85, edgecolor='white')
ax.bar(x,      collab_scores,  w, label='Collaborative',  color='#4CAF50', alpha=0.85, edgecolor='white')
ax.bar(x + w,  hybrid_scores,  w, label='Hybrid',          color='#FF5722', alpha=0.85, edgecolor='white')

ax.set_title('Recommendation System Comparison (Score out of 5)', fontweight='bold', fontsize=13)
ax.set_ylabel('Score (out of 5)')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10)
ax.legend(fontsize=11)
ax.set_ylim(0, 6)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/05_system_comparison.png", dpi=100, bbox_inches='tight')
plt.close()
print("   Saved → outputs/05_system_comparison.png")


# ─────────────────────────────────────────
# STEP 15: Save Recommendation Results
# ─────────────────────────────────────────
print("\n💾 Saving recommendation results to CSV...")

# Save a sample of content-based results
if all_cb_results:
    cb_all = pd.concat([v.assign(Query=k) for k, v in all_cb_results.items()])
    cb_all.to_csv("outputs/content_based_recommendations.csv", index=False)
    print("   Saved → outputs/content_based_recommendations.csv")

if all_cf_results:
    cf_all = pd.concat([v.assign(Query=k) for k, v in all_cf_results.items()])
    cf_all.to_csv("outputs/collaborative_recommendations.csv", index=False)
    print("   Saved → outputs/collaborative_recommendations.csv")

if all_hybrid:
    hy_all = pd.concat([v.assign(Query=k) for k, v in all_hybrid.items()])
    hy_all.to_csv("outputs/hybrid_recommendations.csv", index=False)
    print("   Saved → outputs/hybrid_recommendations.csv")


# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "="*60)
print("  🎉  PROJECT COMPLETE!")
print("="*60)
print("""
  THREE SYSTEMS BUILT:

  A) Content-Based Filtering
     → Uses TF-IDF on song lyrics
     → Cosine Similarity to find similar songs
     → Works even for new users (no history needed)

  B) Collaborative Filtering (KNN)
     → Uses user listening history
     → K-Nearest Neighbors on user-song matrix
     → "People like you also liked..."

  C) Hybrid System
     → Weighted combination of A + B
     → Best of both worlds

  Output files in outputs/ folder:
    01_eda_analysis.png
    02_content_based_results.png
    03_collaborative_results.png
    04_hybrid_*.png
    05_system_comparison.png
    content_based_recommendations.csv
    collaborative_recommendations.csv
    hybrid_recommendations.csv
""")
print("="*60)