from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI


def build_qa_chain(vectorstore):
    """
    Builds Retrieval QA chain.
    """

    llm = ChatOpenAI(model="gpt-3.5-turbo")

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever()
    )

    return qa_chain
