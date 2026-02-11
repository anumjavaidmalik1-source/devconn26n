# github_repo_rag_vuln_agent.py
# GitHub Repo Agent with RAG Embeddings for Vulnerability Detection

import os
from dotenv import load_dotenv
from github import Github, Auth, GithubException
from mistralai import Mistral
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from typing import List, Dict

load_dotenv()

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN") or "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"
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY") or "IGjeRJWU14j5F8pDRoBJjgFsY2w20D0y"

MISTRAL_MODEL = "mistral-large-latest"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, fast

CHUNK_SIZE = 500  # Characters per chunk
TOP_K = 5  # Chunks to retrieve for RAG

MAX_DEPTH = 5
MAX_FILES_PREVIEW = 50
MAX_FILE_SIZE = 100000  # Bytes
MAX_RECENT_COMMITS = 10
MAX_OPEN_ISSUES = 10

# ────────────────────────────────────────────────
# Fetch repo data
# ────────────────────────────────────────────────

def fetch_repo_data(repo_full_name: str) -> Dict:
    try:
        g = Github(auth=Auth.Token(GITHUB_TOKEN)) if GITHUB_TOKEN else Github()
        repo = g.get_repo(repo_full_name)

        data = {
            "metadata": {
                "full_name": repo.full_name,
                "description": repo.description or "(none)",
                "private": repo.private,
                "default_branch": repo.default_branch,
                "stars": repo.stargazers_count,
                "forks": repo.forks_count,
                "watchers": repo.watchers_count,
                "created_at": repo.created_at.strftime("%Y-%m-%d %H:%M") if repo.created_at else "Unknown",
                "updated_at": repo.updated_at.strftime("%Y-%m-%d %H:%M") if repo.updated_at else "Unknown",
                "language": repo.language or "Unknown",
                "license": repo.license.name if repo.license else "No license",
            },
            "branches": [b.name for b in repo.get_branches()],
            "recent_commits": [],
            "open_issues": [],
            "file_paths": [],
            "file_contents": {},  # path: full content for embedding
        }

        # Recent commits
        try:
            for c in repo.get_commits()[:MAX_RECENT_COMMITS]:
                data["recent_commits"].append({
                    "sha": c.sha[:8],
                    "author": c.author.login if c.author else "Unknown",
                    "date": c.commit.author.date.strftime("%Y-%m-%d %H:%M"),
                    "message": c.commit.message.strip().splitlines()[0][:100] + ("..." if len(c.commit.message) > 100 else ""),
                })
        except:
            data["recent_commits"].append({"error": "Commits not accessible"})

        # Open issues
        try:
            for i in repo.get_issues(state="open")[:MAX_OPEN_ISSUES]:
                data["open_issues"].append({
                    "number": i.number,
                    "title": i.title,
                    "author": i.user.login,
                    "created": i.created_at.strftime("%Y-%m-%d %H:%M"),
                    "comments_count": i.comments,
                    "labels": [l.name for l in i.labels],
                })
        except:
            data["open_issues"].append({"error": "Issues not accessible"})

        # Files
        def recurse(path="", depth=0):
            if depth > MAX_DEPTH:
                return
            try:
                contents = repo.get_contents(path)
                count = 0
                for item in contents:
                    count += 1
                    if count > MAX_FILES_PREVIEW:
                        return

                    if item.type == "dir":
                        recurse(item.path, depth + 1)
                    else:
                        if item.size > MAX_FILE_SIZE:
                            continue
                        try:
                            content = item.decoded_content.decode("utf-8", errors="replace")
                            data["file_paths"].append(item.path)
                            data["file_contents"][item.path] = content
                        except:
                            pass
            except:
                pass

        recurse()

        return data

    except GithubException as e:
        return {"error": f"GitHub error {e.status}: {str(e)}"}
    except Exception as e:
        return {"error": str(e)}


# ────────────────────────────────────────────────
# RAG Setup
# ────────────────────────────────────────────────

class SimpleRAG:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None
        self.chunks = []
        self.chunk_metadata = []

    def add_repo_content(self, file_contents: Dict[str, str]):
        self.chunks = []
        self.chunk_metadata = []
        for path, content in file_contents.items():
            # Chunk content
            for i in range(0, len(content), CHUNK_SIZE):
                chunk = content[i:i + CHUNK_SIZE]
                self.chunks.append(chunk)
                self.chunk_metadata.append({"path": path, "start": i})

        if not self.chunks:
            return

        embeddings = self.embedder.encode(self.chunks, convert_to_tensor=True).cpu().numpy()
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def query(self, query: str, k: int = TOP_K) -> List[Dict]:
        if self.index is None:
            return []

        query_emb = self.embedder.encode([query], convert_to_tensor=True).cpu().numpy()
        distances, indices = self.index.search(query_emb, k)
        results = []
        for idx in indices[0]:
            if idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "metadata": self.chunk_metadata[idx],
                })
        return results


# ────────────────────────────────────────────────
# Format context for Mistral (non-RAG)
# ────────────────────────────────────────────────

def build_context(data: dict) -> str:
    # Similar to previous, but abbreviated for brevity
    lines = [
        f"Repo: {data['metadata']['full_name']}",
        f"Description: {data['metadata']['description']}",
        f"Branches: {', '.join(data['branches'])}",
        f"Recent commits: {len(data['recent_commits'])}",
        f"Open issues: {len(data['open_issues'])}",
        # Add more if needed
    ]
    return "\n".join(lines)  # Expand as in previous code


# ────────────────────────────────────────────────
# Mistral query
# ────────────────────────────────────────────────

def ask_mistral(question: str, context: str) -> str:
    client = Mistral(api_key=MISTRAL_API_KEY)
    system = "You are a repo expert. Use the context to answer."
    try:
        resp = client.chat.complete(
            model=MISTRAL_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Context: {context}\nQuestion: {question}"},
            ],
            temperature=0.3,
            max_tokens=1500,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return str(e)


# ────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────

def main():
    print("GitHub Repo RAG Agent for Vulnerability Detection")
    print("Enter repo (owner/repo or URL). Type 'exit' to quit.\n")

    rag = SimpleRAG()

    while True:
        try:
            repo_input = input("Which repo? ").strip()
            if repo_input.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break

            # Clean
            if "github.com/" in repo_input:
                repo_input = repo_input.split("github.com/")[-1].rstrip("/").rstrip(".git")

            print(f"\nLoading {repo_input}...\n")

            data = fetch_repo_data(repo_input)
            if "error" in data:
                print(data["error"])
                continue

            rag.add_repo_content(data["file_contents"])

            print("Embeddings created. Repo ready for queries.")
            print("Ask anything. For vulnerabilities, say 'scan for vulnerabilities'.\n")

            while True:
                question = input("You: ").strip()
                if question.lower() in ["exit", "quit", "q"]:
                    print("Goodbye!")
                    return
                if question.lower() in ["new", "new repo"]:
                    break
                if not question:
                    continue

                print("\nAnalyzing...\n")

                if "vulnerabilit" in question.lower():
                    # Use RAG for vuln scan
                    vuln_query = "code with potential security issues like eval, exec, os.system, hardcoded secrets, insecure imports, SQL injection patterns"
                    relevant_chunks = rag.query(vuln_query, TOP_K)
                    vuln_context = "\n".join([f"From {c['metadata']['path']}: {c['chunk']}" for c in relevant_chunks])
                    answer = ask_mistral("Analyze these code chunks for vulnerabilities. List any issues with severity and fixes.", vuln_context)
                else:
                    # Normal query
                    context = build_context(data)
                    answer = ask_mistral(question, context)

                print("Answer:\n" + answer)
                print("\n" + "─" * 70 + "\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()