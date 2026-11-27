# Demonstration guide

1. Run `streamlit run app.py`.
2. Choose **Upload file** and a short aerial clip.
3. Keep the restricted zone on, enable the tripwire, and set prolonged presence to 2 seconds.
4. Press **Start analysis** and watch boxes change colour as events are raised.
5. In the review queue, select an event to see its snapshot and reasons, then confirm or dismiss it.
6. Download the annotated video and CSV files.
7. For live input, choose **Camera** or **Network stream** and set a session length.

Categories and priorities are rule-based suggestions. The operator decides what they mean.
Military vehicle, soldier and firearm detection need extra trained weights in `models/`.
