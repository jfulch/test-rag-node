import axios, { AxiosInstance } from 'axios';

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatCompletionRequest {
  model: string;
  messages: ChatMessage[];
  temperature?: number;
  max_tokens?: number;
  top_p?: number;
  stream?: boolean;
}

export interface ChatCompletionResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: {
    index: number;
    message: ChatMessage;
    finish_reason: string;
  }[];
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

export interface EmbeddingRequest {
  model: string;
  input: string | string[];
}

export interface EmbeddingResponse {
  object: string;
  data: {
    object: string;
    index: number;
    embedding: number[];
  }[];
  model: string;
  usage: {
    prompt_tokens: number;
    total_tokens: number;
  };
}

export class OpenRouterClient {
  private client: AxiosInstance;
  private apiKey: string;

  constructor(apiKey: string, baseURL: string = 'https://openrouter.ai/api/v1') {
    this.apiKey = apiKey;
    this.client = axios.create({
      baseURL,
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
        'HTTP-Referer': 'http://localhost:3000',
        'X-Title': 'RAG Node.js Application'
      }
    });
  }

  async createChatCompletion(request: ChatCompletionRequest): Promise<ChatCompletionResponse> {
    try {
      const response = await this.client.post('/chat/completions', request);
      return response.data;
    } catch (error: any) {
      if (axios.isAxiosError(error)) {
        throw new Error(`OpenRouter API error: ${error.response?.status} - ${error.response?.data?.error?.message || error.message}`);
      }
      throw error;
    }
  }

  async createEmbedding(request: EmbeddingRequest): Promise<EmbeddingResponse> {
    try {
      const response = await this.client.post('/embeddings', request);
      return response.data;
    } catch (error: any) {
      if (axios.isAxiosError(error)) {
        throw new Error(`OpenRouter API error: ${error.response?.status} - ${error.response?.data?.error?.message || error.message}`);
      }
      throw error;
    }
  }

  async generateEmbedding(text: string, model: string = 'openai/text-embedding-ada-002'): Promise<number[]> {
    const response = await this.createEmbedding({
      model,
      input: text
    });

    if (!response.data || response.data.length === 0) {
      throw new Error('No embedding returned from API');
    }

    return response.data[0].embedding;
  }

  async generateEmbeddings(texts: string[], model: string = 'openai/text-embedding-ada-002'): Promise<number[][]> {
    const response = await this.createEmbedding({
      model,
      input: texts
    });

    if (!response.data || response.data.length === 0) {
      throw new Error('No embeddings returned from API');
    }

    return response.data
      .sort((a, b) => a.index - b.index)
      .map(item => item.embedding);
  }

  async generateResponse(
    messages: ChatMessage[],
    model: string = 'anthropic/claude-3-haiku',
    options: Partial<ChatCompletionRequest> = {}
  ): Promise<string> {
    const request: ChatCompletionRequest = {
      model,
      messages,
      temperature: 0.7,
      max_tokens: 1000,
      ...options
    };

    const response = await this.createChatCompletion(request);
    
    if (response.choices.length === 0) {
      throw new Error('No response choices returned from API');
    }

    return response.choices[0].message.content;
  }

  async isModelAvailable(model: string): Promise<boolean> {
    try {
      // Try a simple test request to check if the model is available
      await this.createChatCompletion({
        model,
        messages: [{ role: 'user', content: 'test' }],
        max_tokens: 1
      });
      return true;
    } catch (error) {
      return false;
    }
  }
}