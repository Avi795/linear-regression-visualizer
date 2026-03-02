# Linear Regression Visualizer (From Scratch)

A small Streamlit app that trains a linear regression model using batch gradient descent (no sklearn) and visualizes:
- Fitted line
- Loss curve
- Training snapshots

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

## Input format

Each line: x,y

Example:
1,2
2,2.7
3,3.4
