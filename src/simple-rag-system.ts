import { OpenRouterClient, ChatMessage } from './openrouter-client';
import { VectorStore, TextChunker, Document, DocumentChunk } from './vector-store';
import { v4 as uuidv4 } from 'uuid';

export interface SimpleRAGConfig {
  openRouterApiKey: string;
  chatModel?: string;
  chunkSize?: number;
  chunkOverlap?: number;
  maxResults?: number;
}

export interface SimpleRAGResponse {
  answer: string;
  sources: DocumentChunk[];
  metadata: {
    tokensUsed?: number;
    model: string;
    retrievedChunks: number;
    searchMethod: string;
  };
}

export class SimpleRAGSystem {
  private openRouterClient: OpenRouterClient;
  private chunks: Map<string, DocumentChunk> = new Map();
  private textChunker: TextChunker;
  private config: Required<SimpleRAGConfig>;

  constructor(config: SimpleRAGConfig) {
    this.config = {
      chatModel: 'anthropic/claude-3-haiku',
      chunkSize: 1000,
      chunkOverlap: 200,
      maxResults: 5,
      ...config
    };

    this.openRouterClient = new OpenRouterClient(this.config.openRouterApiKey);
    this.textChunker = new TextChunker(this.config.chunkSize, this.config.chunkOverlap);
  }

  async addDocument(content: string, metadata?: Record<string, any>): Promise<string> {
    const documentId = uuidv4();
    
    // Chunk the document
    const chunks = this.textChunker.chunkText(content, documentId);
    
    // Store chunks without embeddings
    chunks.forEach(chunk => {
      this.chunks.set(chunk.id, chunk);
    });

    console.log(`Added document ${documentId} with ${chunks.length} chunks`);
    return documentId;
  }

  async addDocuments(documents: Array<{ content: string; metadata?: Record<string, any> }>): Promise<string[]> {
    const documentIds: string[] = [];
    
    for (const doc of documents) {
      const id = await this.addDocument(doc.content, doc.metadata);
      documentIds.push(id);
    }

    return documentIds;
  }

  private findRelevantChunks(question: string, maxResults: number = 5): DocumentChunk[] {
    // Simple keyword-based search
    const questionWords = question.toLowerCase()
      .split(/\s+/)
      .filter(word => word.length > 2) // Filter out short words
      .map(word => word.replace(/[^\w]/g, '')); // Remove punctuation

    const chunkScores: Array<{ chunk: DocumentChunk; score: number }> = [];

    for (const chunk of this.chunks.values()) {
      const chunkText = chunk.content.toLowerCase();
      let score = 0;

      // Count keyword matches
      for (const word of questionWords) {
        const matches = (chunkText.match(new RegExp(word, 'g')) || []).length;
        score += matches;
      }

      // Bonus for exact phrase matches
      if (chunkText.includes(question.toLowerCase())) {
        score += 10;
      }

      if (score > 0) {
        chunkScores.push({ chunk, score });
      }
    }

    return chunkScores
      .sort((a, b) => b.score - a.score)
      .slice(0, maxResults)
      .map(item => item.chunk);
  }

  async query(question: string, context?: string): Promise<SimpleRAGResponse> {
    // Check if we have any documents
    if (this.chunks.size === 0) {
      return {
        answer: "I don't have any documents in my knowledge base yet. Please add some documents first using the 'add-document' command, then ask your question again.",
        sources: [],
        metadata: {
          model: this.config.chatModel,
          retrievedChunks: 0,
          searchMethod: 'keyword'
        }
      };
    }

    // Find relevant chunks using keyword search
    const relevantChunks = this.findRelevantChunks(question, this.config.maxResults);

    if (relevantChunks.length === 0) {
      return {
        answer: "I couldn't find any relevant information in my knowledge base to answer your question. The question might be outside the scope of the documents I have, or try rephrasing with different keywords.",
        sources: [],
        metadata: {
          model: this.config.chatModel,
          retrievedChunks: 0,
          searchMethod: 'keyword'
        }
      };
    }

    // Prepare context from retrieved chunks
    const retrievedContext = relevantChunks
      .map((chunk, index) => `[${index + 1}] ${chunk.content}`)
      .join('\n\n');

    // Create messages for the chat completion
    const messages: ChatMessage[] = [
      {
        role: 'system',
        content: `You are a helpful assistant that answers questions based on the provided context. 
Use only the information from the context to answer questions. If the context doesn't contain 
enough information to answer the question, say so clearly. Always cite which source(s) you 
used by referencing the numbers [1], [2], etc.`
      },
      {
        role: 'user',
        content: `Context:\n${retrievedContext}\n\n${context ? `Additional context: ${context}\n\n` : ''}Question: ${question}`
      }
    ];

    // Generate response
    const response = await this.openRouterClient.createChatCompletion({
      model: this.config.chatModel,
      messages,
      temperature: 0.7,
      max_tokens: 1000
    });

    const answer = response.choices[0]?.message?.content || "Sorry, I couldn't generate a response.";

    return {
      answer,
      sources: relevantChunks,
      metadata: {
        tokensUsed: response.usage.total_tokens,
        model: this.config.chatModel,
        retrievedChunks: relevantChunks.length,
        searchMethod: 'keyword'
      }
    };
  }

  removeDocument(documentId: string): number {
    let removedCount = 0;
    for (const [id, chunk] of this.chunks.entries()) {
      if (chunk.documentId === documentId) {
        this.chunks.delete(id);
        removedCount++;
      }
    }
    return removedCount;
  }

  clearDocuments(): void {
    this.chunks.clear();
  }

  getDocumentCount(): number {
    return this.chunks.size;
  }

  getAllChunks(): DocumentChunk[] {
    return Array.from(this.chunks.values());
  }

  async testConnection(): Promise<boolean> {
    try {
      await this.openRouterClient.generateResponse([
        { role: 'user', content: 'Hello' }
      ], this.config.chatModel);
      return true;
    } catch (error) {
      console.error('Connection test failed:', error);
      return false;
    }
  }

  getConfig(): Required<SimpleRAGConfig> {
    return { ...this.config };
  }
}