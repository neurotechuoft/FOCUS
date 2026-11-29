"""
Project FOCUS · Dashboard

    pip install -r dashboard/requirements.txt
    streamlit run dashboard/app.py

    data.py     finding and loading results, joining them with the labels,
                agreement metrics (no streamlit import, so CI can test it)
    runner.py   runs the pipeline scripts as subprocesses and streams their output
    charts.py   the Altair charts (zoomable, with tooltips, light and dark palettes)
    app.py      the screen (Streamlit): pick data, run, compare with the labels
"""
