# DocuClaude - Premium RAG Chatbot over Company Documents

DocuClaude is a fast, responsive, and beautifully designed Retrieval-Augmented Generation (RAG) chatbot client. It runs a local Node.js Express server to proxy Anthropic Claude API requests (preventing CORS blocks) and uses an in-browser high-performance TF-IDF text search index to retrieve and feed relevant context to Claude.

## Features

- **Gorgeous UI**: Dark mode, glassmorphism, fluid micro-interactions, responsive design, and status indicators.
- **Client-Side Document Processing**: Upload text (`.txt`), markdown (`.md`), JSON (`.json`), CSV (`.csv`), and PDF (`.pdf`) files. PDFs are parsed directly in the browser using PDF.js.
- **In-Browser Search Index**: Uses local TF-IDF vector math to tokenize, score, and rank document chunks relative to the user query.
- **Claude Streaming Responses**: Connects to the local proxy server to stream token responses in real-time.
- **References & Citations**: Renders exact snippets of the document chunks used to formulate the answer, complete with relevance percentages.
- **API Key Configuration**: Enter your API key securely in the UI (saved only to your browser's local storage) or load it via a server-side `.env` file.

---

## Getting Started

### Prerequisites

You need **Node.js** (v16 or higher) installed on your system.

### Installation

1. Open your terminal in the project directory.
2. Install the package dependencies:
   ```bash
   npm install
   ```

### Configuration (Optional)

You can configure your Anthropic API key in two ways:
1. **Frontend (Recommended)**: Paste your `sk-ant-...` key into the Sidebar settings in the browser. It will be stored locally in your browser's storage.
2. **Backend**: Create a `.env` file in the root folder and add your key:
   ```env
   ANTHROPIC_API_KEY=your_anthropic_api_key_here
   PORT=3000
   ```

### Running the App

Start the Express server:
```bash
npm start
```

Now, open your browser and navigate to:
```
http://localhost:3000
```

---

## How to Use

1. Enter your **Anthropic API Key** in the settings section if you didn't create a `.env` file.
2. Under **Knowledge Base**, drag and drop your text, markdown, or PDF files. You will see them appear as "Indexed Documents" with their chunk counts.
3. Start chatting! Select a suggested prompt or type your own question.
4. Review the answer along with the **Sources Used** dropdown below Claude's response.
