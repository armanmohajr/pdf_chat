from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings


def create_vectorstore(text_chunks):
    """
    Creates FAISS vector database from text chunks.
    """

    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.from_texts(
        texts=text_chunks,
        embedding=embeddings
    )

    return vectorstore
