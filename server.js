// server.js — OpenAI-compatible proxy for NVIDIA NIM
// Express 5 compatible. Reasoning-payload logic lives in reasoning.js,
// tool-call leak recovery lives in tools.js.

const express = require('express');
const cors = require('cors');
const axios = require('axios');
const { StringDecoder } = require('string_decoder');
const { timingSafeEqual } = require('crypto');
const { SHOW_REASONING, getReasoningPayload, resolveEffectiveThinking, StreamNormalizer, normalizeNonStreamChoice } = require('./reasoning');
const { extractLeakedToolCalls, ToolCallStreamRecovery } = require('./tools');

const app = express();
const PORT = process.env.PORT || 3000;

// ─── Configuration ───────────────────────────────────────────────────────────

const NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
const NIM_API_KEY = process.env.NIM_API_KEY;
const CLIENT_AUTH_KEY = process.env.CLIENT_AUTH_KEY;
const ENABLE_THINKING_MODE = process.env.ENABLE_THINKING_MODE === 'true';
const SKIP_VALIDATION = process.env.SKIP_VALIDATION === 'true';
const DISCORD_WEBHOOK_URL = process.env.DISCORD_WEBHOOK_URL;

// DEBUG_MODE=true enables verbose logging: the reasoning payload sent on
// each fallback attempt, the full request body and upstream error response
// whenever an attempt fails, and the first few raw/outgoing stream chunks.
const DEBUG_MODE = process.env.DEBUG_MODE === 'true';

const MAX_TOKENS_LIMIT = 65536;

// Time-to-first-byte ceiling for a model attempt before it's treated as
// failed and the fallback chain moves to the next model. Reasoning models
// get a longer allowance since "thinking" before the first token can
// legitimately take much longer than a small fast model.
//
// Both values are env-configurable, but check them against your deployment
// platform's own request duration limit before raising them.
const REQUEST_TIMEOUT_MS = Number(process.env.REQUEST_TIMEOUT_MS) || 180000;
const REASONING_REQUEST_TIMEOUT_MS = Number(process.env.REASONING_REQUEST_TIMEOUT_MS) || 480000;
const VALIDATION_TIMEOUT_MS = 15000;
const MAX_BUFFER_SIZE = 1024 * 1024; // 1MB

if (ENABLE_THINKING_MODE) console.log('[CONFIG] Thinking mode: ENABLED');
if (DEBUG_MODE) console.log('[CONFIG] Debug mode: ENABLED (verbose reasoning + fallback + stream logging)');

// ─── Config validation ──────────────────────────────────────────────────────

function validateConfig() {
  const fatal = (msg) => { console.error(`[FATAL] ${msg}`); process.exit(1); };
  if (!NIM_API_KEY) fatal('NIM_API_KEY is required. Get one at https://build.nvidia.com/');
  if (!CLIENT_AUTH_KEY) {
    console.warn('[WARN] CLIENT_AUTH_KEY not set. All requests will be rejected with 403.');
  }
}
validateConfig();

// ─── Model Mapping ─────────────────────────────────────────────────────────
// Alias names MUST be lowercase: incoming model names are lowercased before
// lookup, so "Gemini-pro" and "gemini-pro" both resolve here.
//
// NOTE: gemini-pro and gemini-flash point at models that appear in the live
// NVIDIA catalog but are not verified as free/available. If one of them
// misbehaves, swap it for another ID from /v1/models.

const MODEL_MAPPING = {
  // Existing Nemotron models
  'gpt-3.5-turbo': 'nvidia/nemotron-3-super-120b-a12b',
  'gpt-4': 'nvidia/nemotron-3-ultra-550b-a55b',

  // Existing MiniMax
  'm3-flash': 'minimaxai/minimax-m3.1-flash',

  // New RP candidates
  'inkling-2-small': 'thinkingmachines/inkling-2-small',
  'nemotron-super-vl': 'nvidia/nemotron-3.5-super-vl-120b-a12b',
  'step-5': 'stepfun-ai/step-5-preview',
  'glm-flash': 'z-ai/glm-5.3-flash',
  'nemotron-bolt': 'nvidia/nemotron-3.5-bolt-e4b',
  'nemotron-lightning': 'nvidia/nemotron-3.5-lightning-30b-a3b'
};

// Default model
const DEFAULT_MODEL = 'minimaxai/minimax-m3.1-flash';

// Fallback models
const FALLBACK_MODELS = [
  'nvidia/nemotron-3.5-super-vl-120b-a12b',
  'thinkingmachines/inkling-2-small',
  'z-ai/glm-5.3-flash'
];

// ─── Middleware ─────────────────────────────────────────────────────────────

app.use(cors());
app.use(express.json({ limit: '50mb' }));


// Catch malformed JSON bodies so clients get a clean OpenAI-style error
// instead of Express's default HTML error page.
app.use((err, req, res, next) => {
  if (err && err.type === 'entity.parse.failed') {
    return res.status(400).json({
      error: {
        message: 'Invalid JSON in request body',
        type: 'invalid_request_error',
        code: 400
      }
    });
  }
  next(err);
});

// Extract token AFTER "Bearer " prefix, compare only the token.
function extractBearerToken(authHeader) {
  if (!authHeader || typeof authHeader !== 'string') return null;
  const trimmed = authHeader.trim();
  if (!trimmed.startsWith('Bearer ')) return null;
  const token = trimmed.slice('Bearer '.length).trim();
  return token || null;
}

function safeTimingEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  try {
    return timingSafeEqual(Buffer.from(a), Buffer.from(b));
  } catch {
    return false;
  }
}

app.use((req, res, next) => {
  if (req.path === '/health' || req.path === '/v1/models' || req.path === '/') {
    return next();
  }

  const token = extractBearerToken(req.headers.authorization);
  if (!token || !CLIENT_AUTH_KEY) {
    return res.status(403).json({
      error: {
        message: 'Forbidden: Invalid or missing authentication',
        type: 'authentication_error',
        code: 403
      }
    });
  }

  if (!safeTimingEqual(token, CLIENT_AUTH_KEY)) {
    return res.status(403).json({
      error: {
        message: 'Forbidden: Invalid authentication credentials',
        type: 'authentication_error',
        code: 403
      }
    });
  }

  next();
});

// ─── Dynamic Model Catalog ────────────────────────────────────────────────

const MODEL_CACHE_TTL_MS =
  Number(process.env.MODEL_CACHE_TTL_MS) || 10 * 60 * 1000;

const DYNAMIC_MODELS_ENABLED =
  process.env.DYNAMIC_MODELS_ENABLED !== 'false';

let modelCatalogCache = {
  ids: [],
  fetchedAt: 0
};

async function fetchLiveModelCatalog(force = false) {
  if (
    !force &&
    modelCatalogCache.ids.length > 0 &&
    Date.now() - modelCatalogCache.fetchedAt < MODEL_CACHE_TTL_MS
  ) {
    return modelCatalogCache.ids;
  }

  const response = await axios.get(`${NIM_API_BASE}/models`, {
    headers: {
      Authorization: `Bearer ${NIM_API_KEY}`,
      'Content-Type': 'application/json'
    },
    timeout: VALIDATION_TIMEOUT_MS
  });

  const ids = [
    ...new Set(
      (response.data.data || [])
        .map(m => m.id)
        .filter(Boolean)
    )
  ];

  modelCatalogCache = {
    ids,
    fetchedAt: Date.now()
  };

  console.log(`[DISCOVERY] Catalog refreshed: ${ids.length} model IDs`);

  return ids;
}

async function fetchLiveModelIds() {
  return new Set(await fetchLiveModelCatalog());
}

// ─── Free Chat Model Filter ───────────────────────────────────────────────

// Curated chat/RP candidates based on the NVIDIA Free Endpoint list.
// This is not an API-verified pricing flag.

const FREE_CHAT_MODEL_HINTS = [
  'minimax-m3.1-flash',
  'nemotron-3-ultra-550b-a55b',
  'nemotron-3-super-120b-a12b',
  'nemotron-3.5-super-vl-120b-a12b',
  'thinkingmachines/inkling-2-small',
  'step-5-preview',
  'glm-5.3-flash',
  'nemotron-3.5-bolt-e4b',
  'nemotron-3.5-lightning-30b-a3b'
];


function getDynamicChatModels(ids) {
  if (!DYNAMIC_MODELS_ENABLED) return [];

  return ids.filter(id => {
    const normalized = id.toLowerCase();

    return FREE_CHAT_MODEL_HINTS.some(hint =>
      normalized.includes(hint.toLowerCase())
    );
  });
}

async function validateModels() {
  if (SKIP_VALIDATION) {
    console.log('[VALIDATION] Skipped (SKIP_VALIDATION=true)');
    return;
  }

  console.log('[VALIDATION] Checking model availability via /v1/models...');
  try {
    const availableModels = await fetchLiveModelIds();

    const invalid = [];
    for (const [alias, nimId] of Object.entries(MODEL_MAPPING)) {
      if (availableModels.has(nimId)) {
        console.log(`[VALIDATION] ✓ ${alias} → ${nimId}`);
      } else {
        console.warn(`[VALIDATION] ✗ ${alias} → ${nimId} (not in catalog)`);
        invalid.push({ alias, nimId, error: 'Model not found in NIM catalog' });
      }
    }

    if (invalid.length > 0) {
      await sendDiscordAlert(invalid);
    } else {
      console.log('[VALIDATION] All models valid.');
    }
  } catch (err) {
    console.warn(`[VALIDATION] /v1/models endpoint failed: ${err.message}. Skipping validation.`);
    console.warn('[VALIDATION] Consider setting SKIP_VALIDATION=true if your NIM provider lacks a model listing endpoint.');
  }
}

async function sendDiscordAlert(invalidModels) {
  if (!DISCORD_WEBHOOK_URL) return;

  const embed = {
    title: '⚠️ NIM Proxy: Model Validation Failed',
    description: `${invalidModels.length} model(s) failed validation. Check NIM catalog for deprecations.`,
    color: 0xff4444,
    timestamp: new Date().toISOString(),
    fields: invalidModels.map(m => ({
      name: `\`${m.alias}\``,
      value: `Backend: \`${m.nimId}\`\nError: \`${m.error}\``,
      inline: true
    }))
  };

  try {
    await axios.post(DISCORD_WEBHOOK_URL, {
      embeds: [embed],
      username: 'NIM Proxy Monitor'
    }, { timeout: 5000 });
    console.log('[DISCORD] Alert sent.');
  } catch (err) {
    console.error('[DISCORD] Failed to send alert:', err.message);
  }
}

// ─── Nemotron Formatting Enforcement ──────────────────────────────────────

 // ─── Model-Specific Formatting Enforcement ────────────────────────────────

const NEMOTRON_MODEL = 'nvidia/nemotron-3-ultra-550b-a55b';
const LIGHTNING_MODEL = 'nvidia/nemotron-3.5-lightning-30b-a3b';

function createLightningStreamFormatter() {
  let inputBuffer = '';
  let shortParagraphs = [];
  let recentSentenceKeys = [];
  let hasEmittedParagraph = false;

  function sentenceKey(sentence) {
    return sentence
      .toLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, ' ')
      .replace(/\s+/g, ' ')
      .trim();
  }

  function cleanParagraph(raw) {
    let paragraph = raw
      .replace(/[*_]/g, '')
      .replace(/\r\n?/g, '\n')
      .replace(/\n/g, ' ')
      .replace(/[ \t]+/g, ' ')
      .trim();

    if (!paragraph) return '';

    // Do not deduplicate quoted dialogue.
    const isDialogue = /^(?:["'“‘])/.test(paragraph);

    if (isDialogue) return paragraph;

    const sentences = paragraph.split(
      /(?<=[.!?])\s+(?=[A-Z"'“‘])/u
    );

    const kept = [];

    for (const sentence of sentences) {
      const key = sentenceKey(sentence);

      if (!key) continue;

      // Remove exact repeated narration only.
      if (recentSentenceKeys.includes(key)) continue;

      kept.push(sentence);
      recentSentenceKeys.push(key);

      // Keep a rolling window of the last 8 narration sentences.
      if (recentSentenceKeys.length > 8) {
        recentSentenceKeys.shift();
      }
    }

    return kept.join(' ').trim();
  }

  function flushShortParagraphs() {
    if (shortParagraphs.length === 0) return '';

    const result = shortParagraphs.join(' ');
    shortParagraphs = [];

    return result;
  }

  function queueParagraph(raw) {
    const paragraph = cleanParagraph(raw);

    if (!paragraph) return [];

    const isDialogue = /^(?:["'“‘])/.test(paragraph);
    const wordCount = paragraph.split(/\s+/).length;

    // Collect short narration fragments.
    const isShortFragment =
      !isDialogue &&
      paragraph.length <= 90 &&
      wordCount <= 10;

    if (isShortFragment) {
      shortParagraphs.push(paragraph);

      // Flush after 4 short fragments.
      if (shortParagraphs.length >= 4) {
        return [flushShortParagraphs()];
      }

      return [];
    }

    // Preserve longer paragraphs and dialogue as separate paragraphs.
    const output = [];
    const pending = flushShortParagraphs();

    if (pending) output.push(pending);

    output.push(paragraph);

    return output;
  }

  function process(content = '', final = false) {
    if (typeof content !== 'string') return '';

    inputBuffer += content.replace(/\r\n?/g, '\n');

    const output = [];

    function emit(paragraph) {
      if (!paragraph) return;

      output.push(
        hasEmittedParagraph ? `\n\n${paragraph}` : paragraph
      );

      hasEmittedParagraph = true;
    }

    // Process only complete paragraphs.
    let separatorIndex;

    while ((separatorIndex = inputBuffer.search(/\n{2,}/)) !== -1) {
      const rawParagraph = inputBuffer.slice(0, separatorIndex);

      inputBuffer = inputBuffer.slice(separatorIndex)
        .replace(/^\n+/, '');

      const paragraphs = queueParagraph(rawParagraph);

      for (const paragraph of paragraphs) {
        emit(paragraph);
      }
    }

    if (final) {
      // Process the remaining incomplete paragraph.
      if (inputBuffer.trim()) {
        const paragraphs = queueParagraph(inputBuffer);

        for (const paragraph of paragraphs) {
          emit(paragraph);
        }
      }

      inputBuffer = '';

      // Flush any remaining short fragments.
      const pending = flushShortParagraphs();

      if (pending) emit(pending);
    }

    return output.join('');
  }

  return { process };
}

// Non-stream response uses the same formatting rules.
function formatLightningText(content) {
  if (typeof content !== 'string') return content;

  const formatter = createLightningStreamFormatter();

  return formatter.process(content, true);
}

function enforceNemotronFormatting(content, model) {
  if (typeof content !== 'string') return content;

  if (model === LIGHTNING_MODEL) {
    return formatLightningText(content);
  }

  if (model === NEMOTRON_MODEL) {
    return content.replace(/[*_]/g, '');
  }

  return content;
}

// ─── Helper: Safe Stream Writing ───────────────────────────────────────────

function safeWrite(res, data) {
  try {
    if (!res.writableEnded && !res.destroyed && res.writable) {
      res.write(data);
      return true;
    }
  } catch (err) {
    console.warn('[STREAM] Write failed:', err.message);
  }
  return false;
}

// ─── Helper: Fallback Chain ─────────────────────────────────────────────────

async function callWithFallback(baseRequest, models, enableThinking, clientReasoningEffort, hasTools) {
  let lastError = null;

  for (const model of models) {
    const timeoutMs = resolveEffectiveThinking(enableThinking, clientReasoningEffort)
      ? REASONING_REQUEST_TIMEOUT_MS
      : REQUEST_TIMEOUT_MS;

    const reasoningPayload = getReasoningPayload(
      model,
      enableThinking,
      clientReasoningEffort,
      hasTools
    );

    const fullRequest = {
      ...baseRequest,
      model,
      ...reasoningPayload
    };

    // Super VL: disable internal reasoning for roleplay.
    if (model === 'nvidia/nemotron-3.5-super-vl-120b-a12b') {
      fullRequest.chat_template_kwargs = {
        ...(baseRequest.chat_template_kwargs || {}),
        ...(reasoningPayload.chat_template_kwargs || {}),
        enable_thinking: false
      };
    }

    if (DEBUG_MODE) {
      console.log(
        `[DEBUG] Attempting ${model} (timeout: ${timeoutMs}ms)`
      );
    }

    try {
      const res = await axios.post(
        `${NIM_API_BASE}/chat/completions`,
        fullRequest,
        {
          headers: {
            Authorization: `Bearer ${NIM_API_KEY}`,
            'Content-Type': 'application/json'
          },
          responseType: baseRequest.stream ? 'stream' : 'json',
          timeout: timeoutMs
        }
      );

      return { response: res, model };

    } catch (err) {
      lastError = err;

      let errorBody = err.response?.data ?? null;

      // Axios may return an error response as a readable stream.
      if (errorBody && typeof errorBody[Symbol.asyncIterator] === 'function') {
        try {
          const chunks = [];
          let totalBytes = 0;
          const maxBytes = 16384;

          for await (const chunk of errorBody) {
            const buffer = Buffer.isBuffer(chunk)
              ? chunk
              : Buffer.from(chunk);

            if (totalBytes < maxBytes) {
              const remaining = maxBytes - totalBytes;
              chunks.push(buffer.subarray(0, remaining));
            }

            totalBytes += buffer.length;
          }

          const rawBody = Buffer.concat(chunks).toString('utf8');

          try {
            errorBody = JSON.parse(rawBody);
          } catch {
            errorBody = rawBody || null;
          }

          if (totalBytes > maxBytes) {
            errorBody = `${typeof errorBody === 'string'
              ? errorBody
              : JSON.stringify(errorBody)} [truncated]`;
          }
        } catch (streamErr) {
          errorBody = `[Could not read upstream error stream: ${streamErr.message}]`;
        }
      }

      const errorMessage =
        errorBody?.error?.message ||
        errorBody?.message ||
        (typeof errorBody === 'string' ? errorBody : null) ||
        err.message;

      console.error(
        `[FALLBACK] Model failed: ${model} | ` +
        `HTTP: ${err.response?.status ?? 'N/A'} | ` +
        `Code: ${err.code ?? 'N/A'} | ` +
        `Message: ${errorMessage}`
      );

      if (errorBody) {
        console.error(
          `[UPSTREAM ERROR BODY] ${model}:`,
          typeof errorBody === 'string'
            ? errorBody
            : JSON.stringify(errorBody)
        );
      }
    }
  }

  throw lastError || new Error('All models failed');
}

// ─── Routes ────────────────────────────────────────────────────────────────

app.get('/', (req, res) => {
  res.type('html').send(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nim-to-openai-proxy</title>
<style>
  body {
    margin: 0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0b0f14;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    text-align: center;
    padding: 24px;
  }
  .card { max-width: 480px; }
  h1 { font-size: 1.3rem; margin: 0 0 0.75rem; }
  p { color: #9aa7b2; line-height: 1.55; margin: 0.5rem 0; }
  code { background: #161b22; padding: 2px 6px; border-radius: 4px; color: #7ee787; }
</style>
</head>
<body>
  <div class="card">
    <h1>it's up.</h1>
    <p>this is an API, not a website. nothing lives at the root path.</p>
    <p>send requests to <code>/v1/chat/completions</code> with an <code>Authorization: Bearer &lt;token&gt;</code> header.</p>
    <p>status check, no token needed: <code>/health</code></p>
    <p>bugs / questions: <a href="https://github.com/skywalker14017/nim-to-openai-proxy" style="color:#7ee787;">open an issue on GitHub</a>, not my DMs</p>
  </div>
</body>
</html>`);
});

app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    version: '2.7.2-stream-summary'
  });
});

// ─── Dynamic Models Endpoint ─────────────────────────────────────────────

app.get('/v1/models', async (req, res) => {
  try {
    const liveIds = await fetchLiveModelCatalog();
    const dynamicIds = getDynamicChatModels(liveIds);

    // Preserve legacy aliases.
    const aliasModels = Object.keys(MODEL_MAPPING).map(id => ({
      id,
      object: 'model',
      created: Math.floor(Date.now() / 1000),
      owned_by: 'nim-proxy',
      model_type: 'alias'
    }));

    // Expose actual NIM model IDs.
    const dynamicModels = dynamicIds.map(id => ({
      id,
      object: 'model',
      created: Math.floor(Date.now() / 1000),
      owned_by: 'nvidia',
      model_type: 'dynamic',
      free_status: 'unverified'
    }));

    // Prevent duplicate IDs between aliases and catalog.
    const combined = new Map();

    for (const model of aliasModels) {
      combined.set(model.id, model);
    }

    for (const model of dynamicModels) {
      if (!combined.has(model.id)) {
        combined.set(model.id, model);
      }
    }

    const data = [...combined.values()];

    res.json({
      object: 'list',
      data,
      catalog: {
        dynamic_enabled: DYNAMIC_MODELS_ENABLED,
        total_catalog_models: liveIds.length,
        total_chat_candidates: dynamicIds.length,
        total_aliases: aliasModels.length,
        checked_at: new Date(modelCatalogCache.fetchedAt).toISOString(),
        cache_ttl_ms: MODEL_CACHE_TTL_MS,
        note: 'Catalog membership does not guarantee free access or inference availability.'
      }
    });

  } catch (err) {
    console.warn(`[MODELS] Dynamic catalog failed: ${err.message}`);

    // If NVIDIA catalog fails, preserve the proxy's old behavior.
    res.json({
      object: 'list',
      data: Object.keys(MODEL_MAPPING).map(id => ({
        id,
        object: 'model',
        created: Math.floor(Date.now() / 1000),
        owned_by: 'nim-proxy'
      })),
      catalog_error: err.message,
      fallback: 'static_aliases'
    });
  }
});

app.post('/v1/chat/completions', async (req, res) => {
  let streamEndedCleanly = false;
  let upstreamStream = null;

  try {
    const { model, max_tokens, temperature, stream, reasoning_effort } = req.body;

    // Case-insensitive alias lookup: JanitorAI may send "Gemini-pro".
    const requestedModel = typeof model === 'string' ? model.trim().toLowerCase() : model;
    let primaryModel = MODEL_MAPPING[requestedModel];

    // Allow direct calls using actual NVIDIA catalog model IDs.
    if (!primaryModel && typeof requestedModel === 'string') {
      try {
        const liveIds = await fetchLiveModelCatalog();
        const dynamicIds = getDynamicChatModels(liveIds);
        const match = dynamicIds.find(id => id.toLowerCase() === requestedModel);

        if (match) {
          primaryModel = match;
          console.log(`[DISCOVERY] Direct model selected: ${match}`);
        }
      } catch (err) {
        console.warn(`[DISCOVERY] Dynamic lookup failed: ${err.message}`);
      }
    }

    // Default behavior for unknown model names.
    if (!primaryModel) {
      console.warn(
        `[PROXY] Unknown model "${model}", falling back to default: ${DEFAULT_MODEL}`
      );
      primaryModel = DEFAULT_MODEL;
    }

    // Dynamic fallback candidates are discovered from the live catalog.
    // Keep the list limited to avoid excessively long fallback chains.
    let dynamicFallbacks = [];

    try {
      const liveIds = await fetchLiveModelCatalog();
      dynamicFallbacks = getDynamicChatModels(liveIds)
        .filter(id => id !== primaryModel)
        .slice(0, 8);
    } catch (err) {
      console.warn(`[DISCOVERY] Dynamic fallback unavailable: ${err.message}`);
    }

    // Dynamic models are prioritized before legacy fallbacks.
    const modelChain = [
      ...new Set([
        primaryModel,
        ...dynamicFallbacks,
        ...FALLBACK_MODELS
      ])
    ];

    // Forward every field the client sent (top_p, stop, seed, tools,
    // tool_choice, response_format, etc.). `model` and `reasoning_effort`
    // are excluded on purpose: model is replaced per-attempt, and
    // reasoning_effort is translated by getReasoningPayload().
    const { model: _droppedModel, reasoning_effort: _droppedReasoningEffort, ...forwardedFields } = req.body;
   
    const baseRequest = {
      ...forwardedFields,
      temperature: temperature ?? 0.7,

      // Prevent negative frequency penalty from encouraging repetition.
      frequency_penalty: 0,

      max_tokens: Math.min(max_tokens ?? 2048, MAX_TOKENS_LIMIT),
      stream: stream || false
    };

    console.log(
      `[REQUEST] model=${requestedModel} stream=${baseRequest.stream} max_tokens=${baseRequest.max_tokens}`
    );

    console.log('[GENERATION PARAMS]', JSON.stringify({
      temperature: baseRequest.temperature,
      top_p: baseRequest.top_p,
      frequency_penalty: baseRequest.frequency_penalty,
      presence_penalty: baseRequest.presence_penalty,
      repetition_penalty: baseRequest.repetition_penalty,
      stop: baseRequest.stop,
      seed: baseRequest.seed,
      max_tokens: baseRequest.max_tokens,
      max_completion_tokens: baseRequest.max_completion_tokens,
      tools: !!baseRequest.tools
    }));

    const { response, model: usedModel } = await callWithFallback(
      baseRequest,
      modelChain,
      ENABLE_THINKING_MODE,
      reasoning_effort,
      !!req.body.tools
    );

    upstreamStream = response.data;
    console.log('[PROXY] Model used:', usedModel);

    // Determine if the client wants legacy inline <thinking> tags in the content stream
    const inlineReasoning = req.headers['x-reasoning-format'] === 'inline';

    if (stream) {
      res.setHeader('Content-Type', 'text/event-stream');
      res.setHeader('Cache-Control', 'no-cache');
      res.setHeader('Connection', 'keep-alive');

      const decoder = new StringDecoder('utf8');
      let buffer = '';
      let reasoningOpen = false;
      let doneSent = false;
      let cleanedUp = false;
      let debugChunks = 0; // limits [DEBUG] stream logging to the first chunks
      // Always-on counters for the [STREAM] Summary log line.
      let statRawContent = 0, statRawReasoning = 0, statOutContent = 0, statFinish = null;
     const normalizer = new StreamNormalizer(usedModel);
       const lightningFormatter = usedModel === LIGHTNING_MODEL
      ? createLightningStreamFormatter()
      : null;
    const toolRecovery = new ToolCallStreamRecovery();

      const cleanup = () => {
        if (cleanedUp) return;
        cleanedUp = true;

        if (upstreamStream) {
          upstreamStream.removeAllListeners();
        }
      };

      const processLine = (line) => {
        if (!line.startsWith('data: ')) return;

        // Exact match only. .includes() would false-positive on any
        // legitimate model output containing the literal "[DONE]".
        if (line.trim() === 'data: [DONE]') {
          if (!doneSent) {
            safeWrite(res, 'data: [DONE]\n\n');
            doneSent = true;
          }
          streamEndedCleanly = true;
          return;
        }

        try {
          const data = JSON.parse(line.slice(6));
          const delta = data.choices?.[0]?.delta;
          if (data.choices?.[0]?.finish_reason) statFinish = data.choices[0].finish_reason;

          if (DEBUG_MODE && debugChunks < 15) {
            console.log('[DEBUG][RAW]', line.slice(0, 300));
          }

          if (delta) {
            statRawContent += (delta.content || '').length;
            statRawReasoning += (delta.reasoning_content || delta.reasoning || '').length;
            const normalizedDelta = normalizer.processDelta(delta);
            let clientContent = '';

           if (normalizedDelta.content) {
            normalizedDelta.content = lightningFormatter
              ? lightningFormatter.process(normalizedDelta.content)
              : enforceNemotronFormatting(normalizedDelta.content, usedModel);
          }

            if (SHOW_REASONING && inlineReasoning) {
              // Inline reasoning format: bake <thinking> tags into content
              // for clients that don't parse structured reasoning fields.
              if (normalizedDelta.reasoning && !reasoningOpen) {
                clientContent += `<thinking>\n${normalizedDelta.reasoning}`;
                reasoningOpen = true;
              } else if (normalizedDelta.reasoning) {
                clientContent += normalizedDelta.reasoning;
              }

              if (normalizedDelta.content && reasoningOpen) {
                clientContent += `\n</thinking>\n\n${normalizedDelta.content}`;
                reasoningOpen = false;
              } else if (normalizedDelta.content) {
                clientContent += normalizedDelta.content;
              }
            } else {
              // Default behavior: clean content, no inline tags
              clientContent = normalizedDelta.content || '';
            }

            // Recover tool calls the backend leaked into content as a raw
            // <tool_call> tag. Must run on the final clientContent.
            const { content: recoveredContent, toolCallDeltas } = toolRecovery.process(clientContent);
            clientContent = recoveredContent;
            if (toolCallDeltas.length > 0) {
              delta.tool_calls = toolCallDeltas;
              if (data.choices[0]) data.choices[0].finish_reason = 'tool_calls';
            }

            delta.content = clientContent;
            statOutContent += clientContent.length;

            // Keep a structured reasoning field alongside inline tags.
            if (SHOW_REASONING && normalizedDelta.reasoning) {
              delta.reasoning = normalizedDelta.reasoning;
              delta.reasoning_content = normalizedDelta.reasoning;
            } else {
              delete delta.reasoning;
              delete delta.reasoning_content;
            }
          }

          if (DEBUG_MODE && debugChunks < 15) {
            console.log('[DEBUG][OUT]', JSON.stringify(data.choices?.[0]).slice(0, 300));
            debugChunks++;
          }

          safeWrite(res, `data: ${JSON.stringify(data)}\n\n`);
        } catch {
          console.warn('[STREAM] Invalid JSON line:', line.slice(0, 100));
          safeWrite(res, `data: ${JSON.stringify({
            error: {
              message: 'Upstream sent malformed chunk',
              type: 'stream_parse_error',
              details: line.slice(0, 100)
            }
          })}\n\n`);
        }
      };

      upstreamStream.on('data', chunk => {
        buffer += decoder.write(chunk);

        if (buffer.length > MAX_BUFFER_SIZE) {
          console.error('[STREAM] Buffer overflow, destroying connection');
          safeWrite(res, `data: ${JSON.stringify({
            error: {
              message: 'Stream buffer overflow',
              type: 'stream_error'
            }
          })}\n\n`);
          safeWrite(res, 'data: [DONE]\n\n');
          res.end();
          upstreamStream.destroy();
          cleanup();
          return;
        }

        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          processLine(line);
        }
      });

      upstreamStream.on('end', () => {
        console.log(`[STREAM] Summary: raw content=${statRawContent}, raw reasoning=${statRawReasoning}, sent content=${statOutContent}, finish=${statFinish}`);
        buffer += decoder.end();
        if (buffer.trim()) {
          for (const line of buffer.split('\n')) {
            processLine(line);
          }
        }

       const flushedDelta = normalizer.flush();

        if (lightningFormatter) {
          flushedDelta.content = lightningFormatter.process(
            flushedDelta.content || '',
            true
          );
        } else if (flushedDelta.content) {
          flushedDelta.content = enforceNemotronFormatting(
            flushedDelta.content,
            usedModel
          );
        }

        // Stream ended while still mid <tool_call> tag (e.g. cut off by
        // max_tokens). Surface the raw partial tag as text instead of
        // silently dropping it.
        const toolRecoveryLeftover = toolRecovery.flush();
        if (toolRecoveryLeftover) {
          console.warn('[TOOL_CALL_RECOVERY] Stream ended mid <tool_call> tag; flushing raw text instead of dropping it.');
          flushedDelta.content = (flushedDelta.content || '') + toolRecoveryLeftover;
        }

        if (flushedDelta.content || flushedDelta.reasoning) {
          let clientContent = '';

          if (SHOW_REASONING && inlineReasoning) {
            if (flushedDelta.reasoning && !reasoningOpen) {
              clientContent += `<thinking>\n${flushedDelta.reasoning}`;
              reasoningOpen = true;
            } else if (flushedDelta.reasoning) {
              clientContent += flushedDelta.reasoning;
            }

            if (flushedDelta.content && reasoningOpen) {
              clientContent += `\n</thinking>\n\n${flushedDelta.content}`;
              reasoningOpen = false;
            } else if (flushedDelta.content) {
              clientContent += flushedDelta.content;
            }
          } else {
            clientContent = flushedDelta.content || '';
          }

          const finalChunk = { choices: [{ delta: {} }] };
          if (clientContent) finalChunk.choices[0].delta.content = clientContent;

          if (SHOW_REASONING && !inlineReasoning && flushedDelta.reasoning) {
            finalChunk.choices[0].delta.reasoning = flushedDelta.reasoning;
            finalChunk.choices[0].delta.reasoning_content = flushedDelta.reasoning;
          }

          if (Object.keys(finalChunk.choices[0].delta).length > 0) {
            safeWrite(res, `data: ${JSON.stringify(finalChunk)}\n\n`);
          }
        }

        // Close an inline <thinking> tag if the model got cut off mid-reasoning.
        if (SHOW_REASONING && inlineReasoning && reasoningOpen) {
          safeWrite(res, `data: ${JSON.stringify({ choices: [{ delta: { content: '\n</thinking>\n' } }] })}\n\n`);
          reasoningOpen = false;
        }

        if (!doneSent) {
          safeWrite(res, 'data: [DONE]\n\n');
        }
        streamEndedCleanly = true;
        if (!res.writableEnded) {
          res.end();
        }
        cleanup();
      });

      upstreamStream.on('error', err => {
        console.error('[STREAM] Upstream error:', err.message);
        if (!res.writableEnded) {
          safeWrite(res, `data: ${JSON.stringify({
            error: {
              message: 'Stream interrupted by upstream error',
              type: 'stream_error'
            }
          })}\n\n`);
          safeWrite(res, 'data: [DONE]\n\n');
          res.end();
        }
        cleanup();
      });

    
      res.on('close', () => {
        const clientGone = !res.writableEnded;

        if (!streamEndedCleanly && clientGone) {
          console.warn('[STREAM] Client disconnected prematurely');
        }

        if (
          clientGone &&
          upstreamStream &&
          !upstreamStream.destroyed &&
          !streamEndedCleanly
        ) {
          upstreamStream.destroy();
        }

        cleanup();
      });

    } else {
      // Non-streaming response
      const openaiResponse = {
        id: `chatcmpl-${Date.now()}`,
        object: 'chat.completion',
        // Report the model that actually answered (may differ from the
        // requested alias if a fallback kicked in).
        model: usedModel,
        created: Math.floor(Date.now() / 1000),
        choices: (response.data.choices || []).map((choice, i) => {
          const normalizedChoice = normalizeNonStreamChoice(choice, usedModel);
          let content = normalizedChoice.message?.content || '';
          const reasoning = normalizedChoice.message?.reasoning || '';
          content = enforceNemotronFormatting(content, usedModel);

          // Recover tool calls the backend leaked into content as a raw
          // <tool_call> tag (see tools.js).
          const { content: cleanedContent, toolCalls: recoveredToolCalls } = extractLeakedToolCalls(content);
          content = cleanedContent;

          if (SHOW_REASONING && inlineReasoning && reasoning) {
            content = `<thinking>\n${reasoning}\n</thinking>\n\n${content}`;
          }

          const finalMessage = { ...normalizedChoice.message, content };

          if (recoveredToolCalls.length > 0) {
            finalMessage.tool_calls = [
              ...(normalizedChoice.message?.tool_calls || []),
              ...recoveredToolCalls
            ];
            // Real OpenAI tool-call responses send content: null.
            if (!finalMessage.content || !finalMessage.content.trim()) {
              finalMessage.content = null;
            }
          }

          if (SHOW_REASONING && reasoning) {
            finalMessage.reasoning = reasoning;
            finalMessage.reasoning_content = reasoning;
          } else {
            delete finalMessage.reasoning;
            delete finalMessage.reasoning_content;
          }

          const finalChoice = {
            ...normalizedChoice,
            index: i,
            message: finalMessage,
            ...(recoveredToolCalls.length > 0 && { finish_reason: 'tool_calls' })
          };
          return finalChoice;
        }),
        usage: response.data.usage || {
          prompt_tokens: 0,
          completion_tokens: 0,
          total_tokens: 0
        }
      };

      res.json(openaiResponse);
    }
  } catch (error) {
    console.error('[PROXY] Fatal error:', error.message);
    console.error('[PROXY] NIM response:', JSON.stringify(error.response?.data ?? null));

    if (!res.headersSent) {
      // Force JSON content type in case the streaming branch already set
      // text/event-stream before failing.
      res.set('Content-Type', 'application/json');
      res.status(error.response?.status || 500).json({
        error: {
          message: error.message,
          type: 'invalid_request_error',
          code: error.response?.status || 500
        }
      });
    } else if (!res.writableEnded) {
      safeWrite(res, `data: ${JSON.stringify({
        error: {
          message: error.message,
          type: 'proxy_error'
        }
      })}\n\n`);
      safeWrite(res, 'data: [DONE]\n\n');
      res.end();
    }

    if (upstreamStream && !upstreamStream.destroyed) {
      upstreamStream.destroy();
    }
  }
});

app.use((req, res) => {
  res.status(404).json({
    error: {
      message: `Endpoint ${req.method} ${req.path} not found`,
      type: 'invalid_request_error',
      code: 404
    }
  });
});

// ─── Startup ───────────────────────────────────────────────────────────────

app.listen(PORT, () => {
  console.log(`[PROXY] Hybrid proxy running on port ${PORT}`);
  console.log(`[PROXY] Max tokens limit: ${MAX_TOKENS_LIMIT}`);
  validateModels().catch(err => {
    console.error('[VALIDATION] Startup check failed:', err.message);
  });
});
