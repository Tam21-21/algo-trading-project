# the entry point of the app: one app for the two parts of the project
# to run it, from the project folder: .venv/bin/python -m streamlit run streamlit_plot/app.py
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Algo trading project", layout="wide")

pages = [st.Page("part_one.py", title="Swing", url_path="swing", default=True),
         st.Page("part_two.py", title="Straddle", url_path="straddle")]
# the data page is shown only where its file is present
if (Path(__file__).resolve().parent / "data.py").exists():
    pages.append(st.Page("data.py", title="Data", url_path="data"))
st.navigation(pages, position="top").run()
