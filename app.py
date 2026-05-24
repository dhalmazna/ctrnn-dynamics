"""
CTRNN Explorer — navigation entrypoint.
Registers pages and delegates rendering to each page file.
"""

import streamlit as st

st.set_page_config(
    page_title="CTRNN Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)

pg = st.navigation([
    st.Page("pages/one_neuron.py",  title="One Neuron"),
    st.Page("pages/two_neuron.py",  title="Two Neurons"),
])
pg.run()
