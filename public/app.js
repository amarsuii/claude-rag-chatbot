// Set up PDF.js worker
pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';

// Application State
const state = {
  apiKey: localStorage.getItem('claude_rag_api_key') || '',
  model: 'claude-3-5-sonnet-20240620',
  documents: [], // Array of { id, name, size, type, content, chunks: [] }
  chunks: [], // All indexed chunks: { docId, docName, text, index }
  chatHistory: [], // Messages sent to API
  isGenerating: false,
};

// Simple Stopwords for TF-IDF Tokenization
const STOPWORDS = new Set([
  'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'arent', 'as', 'at',
  'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'cant', 'cannot', 'could',
  'did', 'didnt', 'do', 'does', 'doesnt', 'doing', 'dont', 'down', 'during', 'each', 'few', 'for', 'from', 'further',
  'had', 'hadnt', 'has', 'hasnt', 'have', 'havent', 'having', 'he', 'hed', 'hell', 'hes', 'her', 'here', 'heres',
  'hers', 'herself', 'him', 'himself', 'his', 'how', 'hows', 'i', 'id', 'ill', 'im', 'ive', 'if', 'in', 'into', 'is',
  'isnt', 'it', 'its', 'itself', 'lets', 'me', 'more', 'most', 'mustnt', 'my', 'myself', 'no', 'nor', 'not', 'of',
  'off', 'on', 'once', 'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'same',
  'shant', 'she', 'shed', 'shell', 'shes', 'should', 'shouldnt', 'so', 'some', 'such', 'than', 'that', 'thats',
  'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'theres', 'these', 'they', 'theyd', 'theyll',
  'theyre', 'theyve', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', 'wasnt',
  'we', 'wed', 'well', 'were', 'weve', 'werent', 'what', 'whats', 'when', 'whens', 'where', 'wheres', 'which',
  'while', 'who', 'whos', 'whom', 'why', 'whys', 'with', 'wont', 'would', 'wouldnt', 'you', 'youd', 'youll',
  'youre', 'youve', 'your', 'yours', 'yourself', 'yourselves'
]);

// Helper: Tokenize and clean text
function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, '') // remove punctuation
    .split(/[\s_]+/) // split by space or underscores
    .filter(word => word.length > 1 && !STOPWORDS.has(word));
}

// TF-IDF Search Engine
class SearchIndex {
  constructor(chunks) {
    this.chunks = chunks;
    this.docCount = chunks.length;
    this.vocab = new Set();
    this.chunkTfs = []; // Array of Maps { term -> tf }
    this.df = {}; // Dictionary { term -> count }
    this.build();
  }

  build() {
    this.vocab.clear();
    this.chunkTfs = [];
    this.df = {};

    this.chunks.forEach((chunk, idx) => {
      const tokens = tokenize(chunk.text);
      const tf = {};
      const uniqueTokensInChunk = new Set();

      tokens.forEach(token => {
        tf[token] = (tf[token] || 0) + 1;
        uniqueTokensInChunk.add(token);
        this.vocab.add(token);
      });

      // Normalize Term Frequency by chunk length
      const chunkLen = tokens.length || 1;
      for (const term in tf) {
        tf[term] = tf[term] / chunkLen;
      }

      this.chunkTfs.push(tf);

      // Increment Document Frequency for IDF calculations
      uniqueTokensInChunk.forEach(token => {
        this.df[token] = (this.df[token] || 0) + 1;
      });
    });
  }

  search(query, topK = 4) {
    if (this.docCount === 0) return [];
    
    const queryTokens = tokenize(query);
    if (queryTokens.length === 0) return [];

    const scores = [];

    // Calculate score for each chunk
    for (let i = 0; i < this.docCount; i++) {
      const tfMap = this.chunkTfs[i];
      let score = 0;

      queryTokens.forEach(token => {
        if (tfMap[token]) {
          // IDF = ln(1 + (Total Documents / Doc Frequency of term))
          const df = this.df[token] || 0;
          const idf = Math.log(1 + (this.docCount / (df + 1))) + 1;
          score += tfMap[token] * idf;
        }
      });

      if (score > 0) {
        scores.push({
          chunk: this.chunks[i],
          score: parseFloat(score.toFixed(4))
        });
      }
    }

    // Sort by score descending and return top K
    return scores
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }
}

let searchIndex = new SearchIndex([]);

// DOM Elements
const elements = {
  apiKeyInput: document.getElementById('api-key'),
  toggleApiKeyBtn: document.getElementById('toggle-api-key'),
  modelSelect: document.getElementById('model-select'),
  uploadZone: document.getElementById('upload-zone'),
  fileInput: document.getElementById('file-input'),
  selectFilesBtn: document.getElementById('select-files-btn'),
  documentList: document.getElementById('document-list'),
  docCount: document.getElementById('doc-count'),
  indexingStatus: document.getElementById('indexing-status'),
  chatMessages: document.getElementById('chat-messages'),
  welcomeScreen: document.getElementById('welcome-screen'),
  clearChatBtn: document.getElementById('clear-chat-btn'),
  chatForm: document.getElementById('chat-form'),
  messageInput: document.getElementById('message-input'),
  sendBtn: document.getElementById('send-btn'),
};

// Initialize App
function init() {
  if (state.apiKey) {
    elements.apiKeyInput.value = state.apiKey;
  }
  setupEventListeners();
  updateIndexingStatus('idle', 'System Ready');
}

// Event Listeners
function setupEventListeners() {
  // API Key Visibility Toggle
  elements.toggleApiKeyBtn.addEventListener('click', () => {
    const isPass = elements.apiKeyInput.type === 'password';
    elements.apiKeyInput.type = isPass ? 'text' : 'password';
    const icon = elements.toggleApiKeyBtn.querySelector('i');
    icon.setAttribute('data-lucide', isPass ? 'eye-off' : 'eye');
    lucide.createIcons();
  });

  // Save API Key on change
  elements.apiKeyInput.addEventListener('input', (e) => {
    state.apiKey = e.target.value.trim();
    localStorage.setItem('claude_rag_api_key', state.apiKey);
  });

  // Model Selection
  elements.modelSelect.addEventListener('change', (e) => {
    state.model = e.target.value;
  });

  // File Upload Handlers
  elements.selectFilesBtn.addEventListener('click', () => elements.fileInput.click());
  elements.fileInput.addEventListener('change', handleFileSelection);

  // Drag & Drop
  elements.uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.add('dragover');
  });

  elements.uploadZone.addEventListener('dragleave', () => {
    elements.uploadZone.classList.remove('dragover');
  });

  elements.uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      processFiles(files);
    }
  });

  // Clear Chat
  elements.clearChatBtn.addEventListener('click', () => {
    state.chatHistory = [];
    // Reset view
    elements.chatMessages.innerHTML = '';
    elements.chatMessages.appendChild(elements.welcomeScreen);
    elements.clearChatBtn.style.display = 'none';
  });

  // Chat Form Submission
  elements.chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    handleChatSubmission();
  });

  // Textarea dynamic height & Send Button enablement
  elements.messageInput.addEventListener('input', (e) => {
    e.target.style.height = 'auto';
    e.target.style.height = (e.target.scrollHeight - 16) + 'px';
    elements.sendBtn.disabled = !e.target.value.trim() || state.isGenerating;
  });

  // Suggestion Cards click
  document.querySelectorAll('.suggestion-card').forEach(card => {
    card.addEventListener('click', () => {
      elements.messageInput.value = card.getAttribute('data-prompt');
      elements.messageInput.dispatchEvent(new Event('input'));
      elements.messageInput.focus();
    });
  });
}

// Update Indexing Status Helper
function updateIndexingStatus(type, text) {
  const indicator = elements.indexingStatus.querySelector('.status-indicator');
  const label = elements.indexingStatus.querySelector('.status-text');
  
  indicator.className = 'status-indicator';
  if (type === 'working') {
    indicator.classList.add('status-working');
  } else if (type === 'ready') {
    indicator.classList.add('status-ready');
  } else {
    indicator.classList.add('status-idle');
  }
  
  label.textContent = text;
}

// File Selection Handler
function handleFileSelection(e) {
  const files = e.target.files;
  if (files.length > 0) {
    processFiles(files);
  }
  // reset file input
  elements.fileInput.value = '';
}

// Core File Processing function
async function processFiles(files) {
  updateIndexingStatus('working', 'Parsing documents...');
  
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    
    // Check size limit (10MB)
    if (file.size > 10 * 1024 * 1024) {
      alert(`File "${file.name}" is too large. Max size is 10MB.`);
      continue;
    }

    try {
      const textContent = await parseFileContent(file);
      const chunks = chunkText(textContent, 900, 150);

      const doc = {
        id: 'doc_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9),
        name: file.name,
        size: formatBytes(file.size),
        type: file.name.split('.').pop().toLowerCase(),
        content: textContent,
        chunks: chunks
      };

      state.documents.push(doc);
    } catch (err) {
      console.error(`Failed to parse file ${file.name}:`, err);
      alert(`Error reading file "${file.name}": ${err.message}`);
    }
  }

  // Re-index all chunks
  rebuildIndex();
  updateDocumentList();
  
  if (state.chunks.length > 0) {
    updateIndexingStatus('ready', `${state.chunks.length} chunks indexed`);
  } else {
    updateIndexingStatus('idle', 'System Ready');
  }
}

// Parser Router based on file type
async function parseFileContent(file) {
  const extension = file.name.split('.').pop().toLowerCase();
  
  if (extension === 'pdf') {
    return await parsePDF(file);
  }

  // Handle Text/Markdown/JSON/CSV via FileReader
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const rawText = e.target.result;
      if (extension === 'json') {
        try {
          // Pretty format JSON for clean chunk parsing
          const obj = JSON.parse(rawText);
          resolve(JSON.stringify(obj, null, 2));
        } catch (err) {
          reject(new Error('Invalid JSON file.'));
        }
      } else {
        resolve(rawText);
      }
    };
    reader.onerror = () => reject(reader.error);
    reader.readAsText(file);
  });
}

// PDF Parser using PDF.js client-side
async function parsePDF(file) {
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
  let text = '';
  
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const pageText = content.items.map(item => item.str).join(' ');
    text += `--- Page ${i} ---\n` + pageText + '\n\n';
  }
  return text;
}

// Document chunking with overlap
function chunkText(text, size = 900, overlap = 150) {
  const chunks = [];
  let index = 0;
  
  while (index < text.length) {
    // Slice chunk
    let chunk = text.substring(index, index + size);
    
    // Clean whitespace
    chunk = chunk.trim();
    if (chunk.length > 50) { // skip tiny fragments
      chunks.push(chunk);
    }
    
    index += (size - overlap);
  }
  return chunks;
}

// Rebuild TF-IDF search index
function rebuildIndex() {
  state.chunks = [];
  state.documents.forEach(doc => {
    doc.chunks.forEach((chunkText, idx) => {
      state.chunks.push({
        docId: doc.id,
        docName: doc.name,
        text: chunkText,
        index: idx
      });
    });
  });
  
  searchIndex = new SearchIndex(state.chunks);
}

// Render document items in sidebar
function updateDocumentList() {
  elements.docCount.textContent = state.documents.length;
  elements.documentList.innerHTML = '';
  
  if (state.documents.length === 0) {
    const emptyState = document.createElement('div');
    emptyState.className = 'empty-docs-state';
    emptyState.innerHTML = `
      <i data-lucide="file-text"></i>
      <p>No documents uploaded yet</p>
    `;
    elements.documentList.appendChild(emptyState);
    lucide.createIcons();
    return;
  }
  
  state.documents.forEach(doc => {
    const item = document.createElement('div');
    item.className = 'doc-item';
    item.innerHTML = `
      <div class="doc-info">
        <i data-lucide="file-text"></i>
        <div class="doc-meta">
          <span class="doc-name" title="${doc.name}">${doc.name}</span>
          <span class="doc-size">${doc.size} &bull; ${doc.chunks.length} chunks</span>
        </div>
      </div>
      <button class="delete-doc" data-id="${doc.id}">
        <i data-lucide="trash-2"></i>
      </button>
    `;
    
    item.querySelector('.delete-doc').addEventListener('click', (e) => {
      e.stopPropagation();
      removeDocument(doc.id);
    });
    
    elements.documentList.appendChild(item);
  });
  
  lucide.createIcons();
}

// Remove document from memory
function removeDocument(id) {
  state.documents = state.documents.filter(d => d.id !== id);
  rebuildIndex();
  updateDocumentList();
  
  if (state.chunks.length > 0) {
    updateIndexingStatus('ready', `${state.chunks.length} chunks indexed`);
  } else {
    updateIndexingStatus('idle', 'System Ready');
  }
}

// Formats file sizes
function formatBytes(bytes, decimals = 1) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

// Chat workflow
async function handleChatSubmission() {
  const query = elements.messageInput.value.trim();
  if (!query || state.isGenerating) return;

  // Clear welcome screen if active
  if (elements.chatMessages.contains(elements.welcomeScreen)) {
    elements.chatMessages.innerHTML = '';
    elements.clearChatBtn.style.display = 'block';
  }

  // Disable inputs
  state.isGenerating = true;
  elements.messageInput.value = '';
  elements.messageInput.dispatchEvent(new Event('input'));
  elements.messageInput.disabled = true;
  elements.sendBtn.disabled = true;

  // Add User Message to UI
  addMessage('user', query);
  
  // RAG: Search relevant chunks
  const searchResults = searchIndex.search(query, 4);
  
  // Format Context Block for System Prompt
  let contextText = '';
  if (searchResults.length > 0) {
    contextText = "Use the following verified document chunks to answer the user's question. If the documents do not contain the answer, politely state that the information isn't available in the uploaded documents. ALWAYS cite your source documents by name when referring to information from them.\n\n";
    searchResults.forEach((res, i) => {
      contextText += `[Document Source #${i+1}] File: ${res.chunk.docName}\nContent:\n${res.chunk.text}\n\n`;
    });
  } else {
    contextText = "No context documents are uploaded or found. Advise the user to upload documents in the sidebar to get started with document-specific Q&A.";
  }

  // Create system instruction
  const systemPrompt = `You are a helpful business document RAG assistant.
Your goal is to answer queries based solely on the provided contexts.
${contextText}`;

  // Add Assistant Message Bubble to UI (with Typing Indicator)
  const assistantBubbleId = addMessage('assistant', '', searchResults);
  const bubbleTextContainer = document.querySelector(`#${assistantBubbleId} .message-text`);
  
  // Append Typing indicator
  const indicator = document.createElement('div');
  indicator.className = 'typing-indicator';
  indicator.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';
  bubbleTextContainer.appendChild(indicator);
  elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;

  // Setup streaming connection
  try {
    state.chatHistory.push({ role: 'user', content: query });

    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        messages: state.chatHistory,
        system: systemPrompt,
        apiKey: state.apiKey,
        model: state.model
      })
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.error || 'Server request failed');
    }

    // Remove typing indicator
    bubbleTextContainer.removeChild(indicator);

    // Stream reader
    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let responseText = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      
      // Keep the last partial line in buffer
      buffer = lines.pop();

      for (const line of lines) {
        const cleaned = line.trim();
        if (!cleaned.startsWith('data: ')) continue;
        
        const dataStr = cleaned.slice(6);
        if (dataStr === '[DONE]') break;

        try {
          const parsed = JSON.parse(dataStr);
          if (parsed.error) {
            throw new Error(parsed.error);
          }
          if (parsed.text) {
            responseText += parsed.text;
            bubbleTextContainer.innerHTML = marked.parse(responseText);
            elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
          }
        } catch (e) {
          console.warn('Failed parsing stream chunk', e);
        }
      }
    }

    // Save response to history
    state.chatHistory.push({ role: 'assistant', content: responseText });

  } catch (err) {
    console.error('Error during generation:', err);
    if (bubbleTextContainer.contains(indicator)) {
      bubbleTextContainer.removeChild(indicator);
    }
    const errText = document.createElement('p');
    errText.style.color = 'var(--danger)';
    errText.innerHTML = `<strong>Error:</strong> ${err.message}`;
    bubbleTextContainer.appendChild(errText);
  } finally {
    // Re-enable input
    state.isGenerating = false;
    elements.messageInput.disabled = false;
    elements.messageInput.focus();
    elements.sendBtn.disabled = !elements.messageInput.value.trim();
  }
}

// Add message to chat screen
function addMessage(role, text, sources = []) {
  const messageId = 'msg_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
  const row = document.createElement('div');
  row.className = `message-row ${role}`;
  row.id = messageId;
  
  const iconName = role === 'user' ? 'user' : 'bot';
  let bubbleHTML = `
    <div class="avatar">
      <i data-lucide="${iconName}"></i>
    </div>
    <div class="message-bubble">
      <div class="message-text">${marked.parse(text || '')}</div>
  `;

  // Append sources block if it's an assistant message with chunks
  if (role === 'assistant' && sources.length > 0) {
    bubbleHTML += `
      <div class="sources-container">
        <button class="sources-toggle">
          <i data-lucide="chevron-down"></i> Sources Used (${sources.length})
        </button>
        <div class="sources-list">
    `;

    sources.forEach(src => {
      // Score in % for user display
      const percent = Math.min(Math.round(src.score * 100), 100);
      bubbleHTML += `
        <div class="source-card">
          <div class="source-header">
            <span class="source-doc-name"><i data-lucide="file-text"></i> ${src.chunk.docName}</span>
            <span class="source-score">Relevance: ${percent}%</span>
          </div>
          <div class="source-snippet">${escapeHtml(src.chunk.text)}</div>
        </div>
      `;
    });

    bubbleHTML += `
        </div>
      </div>
    `;
  }

  bubbleHTML += `</div>`;
  row.innerHTML = bubbleHTML;
  elements.chatMessages.appendChild(row);
  
  // Set toggle action on sources
  if (role === 'assistant' && sources.length > 0) {
    const toggleBtn = row.querySelector('.sources-toggle');
    const sourcesList = row.querySelector('.sources-list');
    toggleBtn.addEventListener('click', () => {
      const active = sourcesList.classList.toggle('show');
      toggleBtn.classList.toggle('active', active);
    });
  }

  lucide.createIcons();
  elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
  return messageId;
}

// Escape HTML utility
function escapeHtml(text) {
  const div = document.createElement('div');
  div.innerText = text;
  return div.innerHTML;
}

// Start application
document.addEventListener('DOMContentLoaded', init);
