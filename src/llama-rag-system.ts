import { 
  VectorStoreIndex, 
  Document as LlamaDocument,
  Settings
} from 'llamaindex';
import { OpenRouterClient, ChatMessage } from './openrouter-client';
import { v4 as uuidv4 } from 'uuid';
import * as fs from 'fs';
import * as path from 'path';

export interface LlamaRAGConfig {
  openRouterApiKey: string;
  chatModel?: string;
  maxResults?: number;
  useOpenRouterEmbeddings?: boolean;
}

export interface LlamaRAGResponse {
  answer: string;
  sources: Array<{
    content: string;
    metadata: any;
    similarity: number;
  }>;
  metadata: {
    tokensUsed?: number;
    model: string;
    retrievedChunks: number;
    searchMethod: string;
  };
}

export class LlamaRAGSystem {
  private index: VectorStoreIndex | null = null;
  private openRouterClient: OpenRouterClient;
  private config: Required<LlamaRAGConfig>;
  private documents: Map<string, LlamaDocument> = new Map();

  constructor(config: LlamaRAGConfig) {
    this.config = {
      chatModel: 'anthropic/claude-3-haiku',
      maxResults: 5,
      useOpenRouterEmbeddings: false,
      ...config
    };

    this.openRouterClient = new OpenRouterClient(this.config.openRouterApiKey);
    
    // Configure LlamaIndex to use OpenAI for embeddings if desired
    if (this.config.useOpenRouterEmbeddings) {
      // Note: This would require OpenAI API key for embeddings
      // Settings.llm = new OpenAI({ apiKey: "your-openai-key" });
    }
  }

  async addDocument(content: string, metadata?: Record<string, any>): Promise<string> {
    const documentId = uuidv4();
    
    // Create LlamaIndex document
    const document = new LlamaDocument({
      text: content,
      id_: documentId,
      metadata: {
        ...metadata,
        documentId,
        addedAt: new Date().toISOString()
      }
    });

    this.documents.set(documentId, document);

    // Rebuild index with all documents
    await this.rebuildIndex();

    console.log(`Added document ${documentId} to LlamaIndex`);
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

  async loadFromDirectory(directoryPath: string): Promise<string[]> {
    try {
      // Manual directory loading since SimpleDirectoryReader might not be available
      const files = fs.readdirSync(directoryPath);
      const documentIds: string[] = [];
      
      for (const filename of files) {
        if (filename.endsWith('.txt')) {
          const filePath = path.join(directoryPath, filename);
          const content = fs.readFileSync(filePath, 'utf-8');
          
          const documentId = uuidv4();
          const document = new LlamaDocument({
            text: content,
            id_: documentId,
            metadata: {
              filename,
              source: 'directory-load',
              documentId,
              addedAt: new Date().toISOString()
            }
          });
          
          this.documents.set(documentId, document);
          documentIds.push(documentId);
        }
      }

      await this.rebuildIndex();
      console.log(`Loaded ${documentIds.length} documents from ${directoryPath}`);
      return documentIds;
    } catch (error) {
      console.error('Error loading directory:', error);
      throw error;
    }
  }

  private async rebuildIndex(): Promise<void> {
    try {
      const allDocuments = Array.from(this.documents.values());
      if (allDocuments.length === 0) {
        this.index = null;
        return;
      }

      // Create new index from all documents
      this.index = await VectorStoreIndex.fromDocuments(allDocuments);
    } catch (error) {
      console.error('Error building index:', error);
      throw error;
    }
  }

  async query(question: string, context?: string): Promise<LlamaRAGResponse> {
    if (!this.index || this.documents.size === 0) {
      return {
        answer: "I don't have any documents in my knowledge base yet. Please add some documents first using the 'add' or 'load-samples' command, then ask your question again.",
        sources: [],
        metadata: {
          model: this.config.chatModel,
          retrievedChunks: 0,
          searchMethod: 'llamaindex-semantic'
        }
      };
    }

    try {
      // Use LlamaIndex's built-in query method for simplicity
      const queryEngine = this.index.asQueryEngine({
        similarityTopK: this.config.maxResults,
      });

      const llamaResponse = await queryEngine.query({
        query: question,
      });

      // Extract the response and try to get sources
      const llamaAnswer = llamaResponse.response || llamaResponse.toString();
      
      // Get source nodes if available
      const sourceNodes = (llamaResponse as any).sourceNodes || [];
      const sources = sourceNodes.map((node: any, index: number) => ({
        content: node.node?.text || node.text || `Source ${index + 1}`,
        metadata: node.node?.metadata || node.metadata || {},
        similarity: node.score || 0.9 // Default similarity if not available
      }));

      // If we don't have good sources, use our OpenRouter approach
      if (sources.length === 0 || !llamaAnswer || llamaAnswer.includes('not enough information')) {
        // Fallback: use LlamaIndex for retrieval, OpenRouter for generation
        const retriever = this.index.asRetriever({
          similarityTopK: this.config.maxResults,
        });

        const retrievedNodes = await retriever.retrieve(question);
        
        const retrievalSources = retrievedNodes.map((node, index) => {
          // Try different ways to get content
          let content = '';
          try {
            content = (node.node as any).text || 
                     (node.node as any).content || 
                     `Retrieved content ${index + 1}`;
          } catch (e) {
            content = `Retrieved content ${index + 1}`;
          }
          
          return {
            content,
            metadata: node.node.metadata || {},
            similarity: node.score || 0
          };
        });

        if (retrievalSources.length === 0) {
          return {
            answer: "I couldn't find any relevant information in my knowledge base to answer your question.",
            sources: [],
            metadata: {
              model: this.config.chatModel,
              retrievedChunks: 0,
              searchMethod: 'llamaindex-semantic'
            }
          };
        }

        // Build context and use OpenRouter
        const retrievedContext = retrievalSources
          .map((source, index) => `[${index + 1}] ${source.content}`)
          .join('\n\n');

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

        const response = await this.openRouterClient.createChatCompletion({
          model: this.config.chatModel,
          messages,
          temperature: 0.7,
          max_tokens: 1000
        });

        const answer = response.choices[0]?.message?.content || "Sorry, I couldn't generate a response.";

        return {
          answer,
          sources: retrievalSources,
          metadata: {
            tokensUsed: response.usage.total_tokens,
            model: this.config.chatModel,
            retrievedChunks: retrievalSources.length,
            searchMethod: 'llamaindex-semantic'
          }
        };
      }

      // Return LlamaIndex response
      return {
        answer: llamaAnswer,
        sources,
        metadata: {
          model: 'llamaindex-builtin',
          retrievedChunks: sources.length,
          searchMethod: 'llamaindex-semantic'
        }
      };

    } catch (error) {
      console.error('Query error:', error);
      throw error;
    }
  }

  removeDocument(documentId: string): boolean {
    const deleted = this.documents.delete(documentId);
    if (deleted) {
      // Rebuild index without the deleted document
      this.rebuildIndex().catch(console.error);
    }
    return deleted;
  }

  clearDocuments(): void {
    this.documents.clear();
    this.index = null;
  }

  getDocumentCount(): number {
    return this.documents.size;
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

  getConfig(): Required<LlamaRAGConfig> {
    return { ...this.config };
  }

  // Quick method to load sample data
  async loadSampleData(): Promise<void> {
    try {
      await this.loadFromDirectory('./data');
    } catch (error) {
      // Fallback to manual loading if directory loading fails
      console.log('Directory loading failed, trying manual approach...');
      
      const fs = require('fs');
      const path = require('path');
      
      const sampleFiles = [
        './data/nodejs-info.txt',
        './data/typescript-info.txt',
        './data/rag-explanation.txt'
      ];

      for (const filename of sampleFiles) {
        try {
          const filePath = path.resolve(filename);
          if (fs.existsSync(filePath)) {
            const content = fs.readFileSync(filePath, 'utf-8');
            await this.addDocument(content, { 
              filename: path.basename(filename),
              source: 'sample-data'
            });
          }
        } catch (err) {
          console.log(`Skipped ${filename}:`, err instanceof Error ? err.message : err);
        }
      }
    }
  }
}