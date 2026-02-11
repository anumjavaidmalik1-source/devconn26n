# GitHub Repo AI Agent + Adaptive Reasoning Agent

A two-module AI system that combines powerful GitHub repository understanding with network-aware adaptive reasoning.

## Project Overview

This project consists of two main modules:

- **Module 2 – GitHub Repo AI Agent**  
  Ingests GitHub repositories (public/private), extracts code/files/commits/issues/branches, creates embeddings, and provides conversational Q&A + vulnerability scanning using RAG.

- **Module 3 – Adaptive Reasoning Agent**  
  A chatbot that dynamically adjusts reasoning depth based on network conditions while maintaining consistent answer quality. Uses self-architected multi-mode reasoning (fast / standard / deep) with no external agent frameworks.

Both modules use Mistral AI as the core LLM and can be run independently or combined.

## Module 2 – GitHub Repo AI Agent

### Features

- Fetch any GitHub repo (public or private with token)
- Read code, README, commit history, branches, open issues
- Chunk & embed content using sentence-transformers
- In-memory FAISS vector store for semantic search
- RAG-powered answers (retrieves relevant code chunks)
- Vulnerability scanning mode (detects common security issues)
- Conversational interface

### Tech Stack (Module 2)

- Python 3.11+
- PyGithub
- Mistral AI (mistral-large-latest)
- sentence-transformers (all-MiniLM-L6-v2)
- FAISS (faiss-cpu)
- python-dotenv

### Setup (Module 2)

```bash
pip install PyGithub mistralai python-dotenv sentence-transformers faiss-cpu