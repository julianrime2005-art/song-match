import streamlit as st
## Imports songs from the backend code
from recommender import songs, recommend_by_index

st.set_page_config(page_title="Song Match", page_icon="🎵", layout="wide")

## Title screen

st.title("Song Match")
st.write("Find songs that sound like the one you love.")
st.write("Songs loaded:", len(songs))

## text box
query = st.text_input("Search for a song").strip()

## these will be the weight controls
with st.sidebar:
    st.header("Adjust weights")
    energy_weight = st.select_slider(
        "energy",
        options=["off", "low", "med", "high"],
        value = "med"
    )

    danceability_weight = st.select_slider(
        "danceability",
        options=["off", "low", "med", "high"],
        value = "med"
    )

    acousticness_weight = st.select_slider(
        "acousticness",
        options=["off", "low", "med", "high"],
        value = "med"
    )

    instrumentalness_weight = st.select_slider(
        "instrumentalness",
        options=["off", "low", "med", "high"],
        value = "med"
    )

    speechiness_weight = st.select_slider(
        "speechiness",
        options=["off", "low", "med", "high"],
        value = "med"
    )

    loudness_weight = st.select_slider(
        "loudness",
        options=["off", "low", "med", "high"],
        value = "med"
    )

    genre_weight = st.select_slider(
        "genre",
        options=["off", "low", "med", "high"],
        value = "med"
    )
# creates the weights dictionary to be looked at by the reccomender
weights = {
    "danceability": danceability_weight,
    "energy": energy_weight,
    "acousticness": acousticness_weight,
    "instrumentalness": instrumentalness_weight,
    "speechiness": speechiness_weight,
    "loudness": loudness_weight,
    "genre": genre_weight,
}

## checks and finds information needed for the matcher

if query:
    ## trys to find the song you are looking for
    matches = songs[
        songs["track_name"].str.lower().str.contains(query.lower(), regex=False, na=False)
    ]
    ##error message
    if len(matches) == 0:
        st.warning("No song found, try checking your spelling or try another song")      
    
    ## this is what actually makes the drop down and allows the user to pick their exact song
    else:
        st.write("Found", len(matches), "songs with ", query, "in their names") 
        picked = st.selectbox(
            "Pick your song",
            matches.head(20).index,
            format_func=lambda i: f"{songs.loc[i, 'track_name']} — {songs.loc[i, 'artists']}"
        )
        st.write("You picked: ", songs.loc[picked, 'track_name'],"| artist: ", songs.loc[picked, "artists"],"| genre: ", songs.loc[picked, "genre_text"], "| popularity: ", songs.loc[picked, "popularity"])
        results = recommend_by_index(picked, **weights)
        if results is None:
            st.warning("all of the weights are set to off")
        else:
            st.subheader("10 most similar songs")
            results["match"] = (1 - results["distance"] / results["distance"].max()) * 100
            st.dataframe(
                results[["track_name", "artists", "genre_text", "match"]],
                hide_index=True,
                column_config={
                    "track_name": "Song",
                    "artists": "Artist",
                    "genre_text": "Genre",
                    "match": st.column_config.ProgressColumn(
                        "Match", min_value=0, max_value=100, format="%d"
                    ),
                },
            )
