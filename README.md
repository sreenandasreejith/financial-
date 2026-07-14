💰 Financial AI Assistant using RAG (Retrieval-Augmented Generation)
📌 Overview

The Financial AI Assistant is an AI-powered document question-answering application built using Streamlit, LangChain, ChromaDB, and Large Language Models (LLMs). The application allows users to upload financial documents (PDF, PNG, JPG, JPEG), automatically indexes the document using embeddings, and answers natural language questions based on the uploaded content.

Instead of generating responses from general knowledge, the assistant retrieves the most relevant information from the uploaded document, making the answers accurate, reliable, and context-aware.

🚀 Features
📄 Upload financial documents (PDF, PNG, JPG, JPEG)
🔍 Automatic document processing and text extraction
🧠 Retrieval-Augmented Generation (RAG)
📚 Vector database using ChromaDB
🤖 AI-powered question answering
💬 Interactive chat interface
📌 Displays retrieved source context for transparency
🗂 Stores processed documents in a vector database
🗑 Clear all indexed documents with one click
⚡ Fast semantic search using embeddings

🛠 Tech Stack
Technology	Purpose
Python	Backend Development
Streamlit	Web Interface
LangChain	RAG Pipeline
ChromaDB	Vector Database
HuggingFace Embeddings	Text Embeddings
Ollama / LLM	Response Generation
PyPDF	PDF Text Extraction

📂 Project Structure
Financial-AI-Assistant/
│
├── app.py
├── config.py
├── requirements.txt
├── .env
│
├── documents/
│
├── loaders/
│   └── pdf_loader.py
│
├── embeddings/
│   └── vector_store.py
│
├── rag/
│   └── generator.py
│
├── utils/
│
└── vectorstore/

⚙️ How It Works
Upload a financial document.
Extract text from the document.
Split the text into manageable chunks.
Generate embeddings for each chunk.
Store embeddings in ChromaDB.
User asks a question.
Retrieve the most relevant document chunks.
Send retrieved context to the LLM.
Generate an accurate answer based only on the uploaded document.
Display both the answer and retrieved source context.

📸 Application Preview

The application provides an intuitive interface where users can:

Upload financial documents
Process documents into a vector database
Ask questions in natural language
View AI-generated answers
Inspect retrieved source chunks for better explainability


🔄 RAG Workflow
User Uploads Document
          │
          ▼
Text Extraction
          │
          ▼
Chunking
          │
          ▼
Embedding Generation
          │
          ▼
Chroma Vector Store
          │
          ▼
User Question
          │
          ▼
Similarity Search
          │
          ▼
Relevant Context
          │
          ▼
LLM
          │
          ▼
Final Answer

▶️ Installation


🎯 Future Enhancements
Multi-document support
Chat history
OCR for scanned PDFs
Voice-based document querying
Table extraction from financial reports
Graph and chart understanding
Support for Excel and Word documents
Evaluation metrics (Faithfulness, Context Precision, Answer Relevancy)

📈 Skills Demonstrated
Retrieval-Augmented Generation (RAG)
Large Language Models (LLMs)
Prompt Engineering
Semantic Search
Vector Databases
Embeddings
Natural Language Processing (NLP)
Streamlit Application Development
LangChain Framework
Python Programming
