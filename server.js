const express = require('express');
const cors = require('cors');
const dotenv = require('dotenv');
const { Anthropic } = require('@anthropic-ai/sdk');
const path = require('path');

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json({ limit: '50mb' })); // Support larger payloads for document context
app.use(express.static(path.join(__dirname, 'public')));

// API Chat Proxy Endpoint with Streaming Support
app.post('/api/chat', async (req, res) => {
  const { messages, system, apiKey: clientApiKey, model = 'claude-3-5-sonnet-20240620' } = req.body;

  // Prioritize client-provided key, fallback to server environment variable
  const apiKey = clientApiKey || process.env.ANTHROPIC_API_KEY;

  if (!apiKey) {
    return res.status(400).json({
      error: 'Anthropic API key is missing. Please provide it in the UI settings or configure it on the server.'
    });
  }

  try {
    const anthropic = new Anthropic({ apiKey });

    // Set up Server-Sent Events headers for streaming
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    const stream = await anthropic.messages.create({
      model: model,
      max_tokens: 4000,
      system: system,
      messages: messages,
      stream: true,
    });

    for await (const chunk of stream) {
      if (chunk.type === 'content_block_delta' && chunk.delta?.text) {
        res.write(`data: ${JSON.stringify({ text: chunk.delta.text })}\n\n`);
      }
    }

    res.write('data: [DONE]\n\n');
    res.end();
  } catch (error) {
    console.error('Error calling Anthropic API:', error);
    // If headers haven't been sent yet, send a standard JSON error
    if (!res.headersSent) {
      res.status(500).json({ error: error.message || 'An error occurred during communication with Claude.' });
    } else {
      // If streaming has started, write the error block and end
      res.write(`data: ${JSON.stringify({ error: error.message || 'Error occurred during generation.' })}\n\n`);
      res.end();
    }
  }
});

// Serve frontend for all other requests
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`Server is running at http://localhost:${PORT}`);
});
