##1
import pandas as pd
import numpy as np

# ---------- 1. Load the data ----------
spotify = pd.read_csv("spotify-tracks-dataset-detailed.csv")

# The 6 numeric features used for similarity (key, mode, liveness left out)
FEATURES = ["danceability", "energy",
            "acousticness", "instrumentalness",
            "speechiness", "loudness"]

# Everything the user can weight: the 6 features plus genre
ALL_WEIGHTS = FEATURES + ["genre"]

# What each weight setting means numerically
WEIGHT_LEVELS = {"off": 0, "low": 0.5, "med": 1, "high": 2}

# How big a genre mismatch is, in the same units as the scaled features
# (0.5 = half a standard deviation). At this size, Low/Med/High give clearly
# different results: in testing, about 42% / 66% / 84% of the top 10 shared
# a genre with the starting song, vs. 7% with genre Off.
GENRE_GAP = 0.5

#  ---------- 2. Remove duplicates, keeping every genre ----------
# The same song by the same artist can appear several times, often under
# different genres. First collect ALL genres each song is listed under...
genre_lists = (spotify
               .groupby(["track_name", "artists"], dropna=False)["track_genre"]
               .agg(lambda g: sorted(set(g)))
               .rename("genres")
               .reset_index())

# ...then keep only the most popular copy of each song+artist,
# and attach its full genre list.
songs = (spotify
         .sort_values("popularity", ascending=False)
         .drop_duplicates(subset=["track_name", "artists"])
         .merge(genre_lists, on=["track_name", "artists"], how="left")
         .reset_index(drop=True))
songs["genre_text"] = songs["genres"].str.join(", ")

# ---------- 3. Put every feature on the same scale ----------
# Loudness runs from about -50 to +5, while the others run 0 to 1.
# Without rescaling, loudness would swamp everything else. Standardizing
# (subtract the mean, divide by the standard deviation) makes a
# "1 unit" difference mean the same thing for every feature.
means = songs[FEATURES].mean()
stds = songs[FEATURES].std()
scaled = (songs[FEATURES] - means) / stds

# ---------- 4. Build a song-by-genre table ----------
# One row per song, one True/False column per genre.
# Two songs "share a genre" if they have True in any of the same columns.
genre_list = songs["genres"].explode()
genre_table = pd.get_dummies(genre_list).groupby(level=0).max()

# ---------- 5. Find the song the user typed ----------
def find_song(name, artist=None):
    """Return the row number of the chosen song, or None if not found."""
    matches = songs[songs["track_name"].str.lower() == name.lower()]

    # No exact match: try songs whose name contains the text
    if matches.empty:
        matches = songs[songs["track_name"].str.lower()
                        .str.contains(name.lower(), regex=False, na=False)]

    if artist is not None:
        matches = matches[matches["artists"].str.lower()
                          .str.contains(artist.lower(), regex=False, na=False)]

    if matches.empty:
        print(f"No song found matching '{name}'.")
        return None

    if len(matches) == 1:
        return matches.index[0]

    # Several matches: let the user pick (most popular listed first)
    matches = matches.head(15)
    print(f"Several songs match '{name}'. Pick one:")
    for i, (_, row) in enumerate(matches.iterrows(), start=1):
        print(f"  {i}. {row['track_name']} - {row['artists']}  "
              f"(genre: {row['genre_text']}, popularity: {row['popularity']})")
    choice = int(input("Enter the number: "))
    return matches.index[choice - 1]

    # ---------- 6. Score every song and return the top 10 ----------
def recommend(name, artist=None, n=10, **weights):
    """
    Example:
        recommend("Blinding Lights", danceability="high", genre="low")
    Anything you don't set is "med".
    """
    idx = find_song(name, artist)
    if idx is None:
        return None


    # Turn Off/Low/Med/High into numbers, defaulting to Med
    w = {f: WEIGHT_LEVELS[weights.get(f, "med").lower()] for f in ALL_WEIGHTS}
    if sum(w.values()) == 0:
        print("All weights are Off, so there's nothing to compare on.")
        return None

    # Audio features: square the gap between the two songs on each feature
    # and multiply by that feature's weight.
    w_features = np.array([w[f] for f in FEATURES])
    diff = scaled.values - scaled.values[idx]
    total = (diff ** 2 * w_features).sum(axis=1)

    # Genre: 0 if the songs share any genre, otherwise a gap of GENRE_GAP
    shares_genre = (genre_table.values & genre_table.values[idx]).any(axis=1)
    genre_diff = np.where(shares_genre, 0, GENRE_GAP)
    total = total + w["genre"] * genre_diff ** 2

    # Add it all up and take the square root. Smaller = more similar.
    distance = np.sqrt(total)

    results = songs.copy()
    results["distance"] = distance
    results["same_genre"] = shares_genre
    results = results.drop(index=idx)  # don't recommend the song itself

    top = results.nsmallest(n, "distance")

    picked = songs.loc[idx]
    print(f"\nSongs most similar to: {picked['track_name']} - {picked['artists']}"
          f"  (genre: {picked['genre_text']})")
    print("Weights:", {f: weights.get(f, "med") for f in ALL_WEIGHTS}, "\n")

    columns = (["track_name", "artists", "genre_text", "same_genre", "distance"]
               + FEATURES)
    return top[columns].reset_index(drop=True).round(3)

def recommend_by_index(idx, n=10, **weights):
    """
    Example:
        recommend_by_index(24, danceability="high", genre="low")
    idx is the song's row number in songs. Anything you don't set is "med".
    """

    # Turn Off/Low/Med/High into numbers, defaulting to Med
    w = {f: WEIGHT_LEVELS[weights.get(f, "med").lower()] for f in ALL_WEIGHTS}
    if sum(w.values()) == 0:
        print("All weights are Off, so there's nothing to compare on.")
        return None

    # Audio features: square the gap between the two songs on each feature
    # and multiply by that feature's weight.
    w_features = np.array([w[f] for f in FEATURES])
    diff = scaled.values - scaled.values[idx]
    total = (diff ** 2 * w_features).sum(axis=1)

    # Genre: 0 if the songs share any genre, otherwise a gap of GENRE_GAP
    shares_genre = (genre_table.values & genre_table.values[idx]).any(axis=1)
    genre_diff = np.where(shares_genre, 0, GENRE_GAP)
    total = total + w["genre"] * genre_diff ** 2

    # Add it all up and take the square root. Smaller = more similar.
    distance = np.sqrt(total)

    results = songs.copy()
    results["distance"] = distance
    results["same_genre"] = shares_genre
    results = results.drop(index=idx)  # don't recommend the song itself

    top = results.nsmallest(n, "distance")

    columns = (["track_name", "artists", "genre_text", "same_genre", "distance"]
               + FEATURES)
    return top[columns].reset_index(drop=True).round(3)