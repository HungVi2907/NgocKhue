"""Local Streamlit interface for the locked Stage 4 sentiment model."""

from pathlib import Path

import streamlit as st

from inference import SentimentClassifier


MAX_CHARACTERS = 1_000
LABEL_COLORS = {"negative": "red", "neutral": "gray", "positive": "green"}
PREDICTION_KEY = "last_prediction"


@st.cache_resource(show_spinner="Loading the local classifier…")
def load_classifier() -> SentimentClassifier:
    return SentimentClassifier()


def main() -> None:
    st.set_page_config(page_title="Twitter Sentiment Analyzer", layout="wide")
    st.html(Path(__file__).with_name("styles.css"))
    st.title("Twitter Sentiment Analyzer")
    st.write("Classify an English tweet as negative, neutral, or positive.")

    try:
        classifier = load_classifier()
    except FileNotFoundError:
        st.error("The Stage 4 model files are missing. Restore the selected artifact and reload the app.")
        return
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"The Stage 4 classifier could not be loaded. {error}")
        return

    st.session_state["model_run_id"] = classifier.run_id
    st.session_state["model_load_ms"] = classifier.load_ms
    input_column, result_column = st.columns([1.12, 1], gap="medium")
    with input_column, st.container(border=True, key="tweet_panel"):
        st.subheader("Tweet")
        with st.form("tweet_form", border=False):
            tweet = st.text_area(
                "English tweet", placeholder="Paste a tweet here…", height=171,
                key="tweet", label_visibility="collapsed",
            )
            st.caption(f"Up to {MAX_CHARACTERS:,} characters")
            submitted = st.form_submit_button("Analyze sentiment", type="primary")

        if submitted:
            st.session_state.pop(PREDICTION_KEY, None)
            if not tweet.strip():
                st.warning("Enter a tweet containing text.")
            elif len(tweet) > MAX_CHARACTERS:
                st.warning(f"Shorten the tweet to {MAX_CHARACTERS:,} characters or fewer.")
            else:
                st.session_state[PREDICTION_KEY] = classifier.predict(tweet)

    with result_column, st.container(border=True, key="result_panel"):
        st.subheader("Prediction")
        prediction = st.session_state.get(PREDICTION_KEY)
        if prediction is None:
            st.info("Analyze a tweet to see its predicted sentiment.")
        else:
            st.badge(prediction.label.title(), color=LABEL_COLORS[prediction.label])
            st.caption(f"CPU inference · {prediction.inference_ms:.1f} ms")
            if st.toggle("Show class scores", value=True, key="show_scores"):
                for name, score in prediction.scores.items():
                    st.progress(score, text=f"{name.title()} · {score:.1%}")
                st.caption("Softmax scores from the classifier")

    with st.container(border=True, key="model_panel"):
        st.markdown(f"**{classifier.name}** · Trained on TweetEval Sentiment")
        st.caption("Sarcasm, missing context, and unfamiliar topics can change the intended sentiment.")


main()
