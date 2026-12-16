# RAG-Testing

## Run the Streamlit app

Install the dependencies, then start the app:

```bash
pip install -r requirements.txt && streamlit run app.py
```

Place your `sample_college_handbook.pdf` in the project directory. The handbook
is kept local and excluded from Git. The app stores its FAISS index in
`faiss_index/`, reuses it on later launches, and rebuilds it if the PDF changes.

Set the API key in a local `.env` file (ignored by Git):

```bash
cp .env.example .env
```

Replace the placeholder with your Google API key. You can also set
`GOOGLE_API_KEY` in the process environment instead. The key is used to create
embeddings and generate answers with Gemini.
