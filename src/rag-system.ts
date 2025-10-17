import { OpenRouterClient, ChatMessage } from './openrouter-client';
import { VectorStore, TextChunker, Document, DocumentChunk, SimilarityResult } from './vector-store';
import { v4 as uuidv4 } from 'uuid';

export interface RAGConfig {
  openRouterApiKey: string;
  embeddingModel?: string;
  chatModel?: string;
  chunkSize?: number;
  chunkOverlap?: number;
  similarityThreshold?: number;
  maxResults?: number;
}

export interface RAGResponse {
  answer: string;
  sources: SimilarityResult[];
  metadata: {
    tokensUsed?: number;
    model: string;
    retrievedChunks: number;
  };
}

export class RAGSystem {
  private openRouterClient: OpenRouterClient;
  private vectorStore: VectorStore;
  private textChunker: TextChunker;
  private config: Required<RAGConfig>;

  constructor(config: RAGConfig) {
    this.config = {
      embeddingModel: 'openai/text-embedding-ada-002',
      chatModel: 'anthropic/claude-3-haiku',
      chunkSize: 1000,
      chunkOverlap: 200,
      similarityThreshold: 0.7,
      maxResults: 5,
      ...config
    };

    this.openRouterClient = new OpenRouterClient(this.config.openRouterApiKey);
    this.vectorStore = new VectorStore();
    this.textChunker = new TextChunker(this.config.chunkSize, this.config.chunkOverlap);
  }

  async addDocument(content: string, metadata?: Record<string, any>): Promise<string> {
    const documentId = uuidv4();
    const document: Document = {
      id: documentId,
      content,
      metadata
    };

    // Chunk the document
    const chunks = this.textChunker.chunkText(content, documentId);
    
    // Generate embeddings for each chunk
    const chunkTexts = chunks.map(chunk => chunk.content);
    const embeddings = await this.openRouterClient.generateEmbeddings(chunkTexts, this.config.embeddingModel);

    // Add embeddings to chunks and store them
    const chunksWithEmbeddings: DocumentChunk[] = chunks.map((chunk, index) => ({
      ...chunk,
      embedding: embeddings[index]
    }));

    this.vectorStore.addChunks(chunksWithEmbeddings);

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

  async query(question: string, context?: string): Promise<RAGResponse> {
    // Check if we have any documents in the knowledge base
    if (this.vectorStore.size() === 0) {
      return {
        answer: "I don't have any documents in my knowledge base yet. Please add some documents first using the 'add-document' command, then ask your question again.",
        sources: [],
        metadata: {
          model: this.config.chatModel,
          retrievedChunks: 0
        }
      };
    }

    // Generate embedding for the question
    const queryEmbedding = await this.openRouterClient.generateEmbedding(question, this.config.embeddingModel);

    // Find similar chunks
    const similarChunks = this.vectorStore.findSimilar(
      queryEmbedding,
      this.config.similarityThreshold,
      this.config.maxResults
    );

    if (similarChunks.length === 0) {
      return {
        answer: "I couldn't find any relevant information in my knowledge base to answer your question. The question might be outside the scope of the documents I have, or you might want to try lowering the similarity threshold.",
        sources: [],
        metadata: {
          model: this.config.chatModel,
          retrievedChunks: 0
        }
      };
    }

    // Prepare context from retrieved chunks
    const retrievedContext = similarChunks
      .map((result, index) => `[${index + 1}] ${result.chunk.content}`)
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
      sources: similarChunks,
      metadata: {
        tokensUsed: response.usage.total_tokens,
        model: this.config.chatModel,
        retrievedChunks: similarChunks.length
      }
    };
  }

  async streamQuery(question: string, context?: string, onChunk?: (chunk: string) => void): Promise<RAGResponse> {
    // For now, this is a placeholder for streaming functionality
    // OpenRouter supports streaming, but we'll implement it as a regular query for simplicity
    const result = await this.query(question, context);
    
    if (onChunk) {
      // Simulate streaming by sending the full response
      onChunk(result.answer);
    }

    return result;
  }

  removeDocument(documentId: string): number {
    return this.vectorStore.removeDocument(documentId);
  }

  clearDocuments(): void {
    this.vectorStore.clear();
  }

  getDocumentCount(): number {
    return this.vectorStore.size();
  }

  getAllChunks(): DocumentChunk[] {
    return this.vectorStore.getAllChunks();
  }

  getDocumentsByMetadata(key: string, value: any): DocumentChunk[] {
    return this.vectorStore.getAllChunks().filter(chunk => 
      chunk.metadata && chunk.metadata[key] === value
    );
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

  getConfig(): Required<RAGConfig> {
    return { ...this.config };
  }

  updateConfig(newConfig: Partial<RAGConfig>): void {
    this.config = { ...this.config, ...newConfig };
  }
}