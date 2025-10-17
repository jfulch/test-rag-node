import dotenv from 'dotenv';

// Load environment variables
dotenv.config();

export interface Config {
  openRouterApiKey: string;
  defaultEmbeddingModel: string;
  defaultChatModel: string;
  similarityThreshold: number;
  maxResults: number;
}

export function loadConfig(): Config {
  const openRouterApiKey = process.env.OPENROUTER_API_KEY;
  
  if (!openRouterApiKey) {
    throw new Error('OPENROUTER_API_KEY environment variable is required');
  }

  return {
    openRouterApiKey,
    defaultEmbeddingModel: process.env.DEFAULT_EMBEDDING_MODEL || 'text-embedding-3-small',
    defaultChatModel: process.env.DEFAULT_CHAT_MODEL || 'anthropic/claude-3-haiku',
    similarityThreshold: parseFloat(process.env.SIMILARITY_THRESHOLD || '0.7'),
    maxResults: parseInt(process.env.MAX_RESULTS || '5', 10)
  };
}

export function validateConfig(config: Config): void {
  if (!config.openRouterApiKey) {
    throw new Error('OpenRouter API key is required');
  }

  if (config.similarityThreshold < 0 || config.similarityThreshold > 1) {
    throw new Error('Similarity threshold must be between 0 and 1');
  }

  if (config.maxResults < 1) {
    throw new Error('Max results must be at least 1');
  }
}