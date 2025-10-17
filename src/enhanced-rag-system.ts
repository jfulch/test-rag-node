import { OpenRouterClient } from './openrouter-client';
import { v4 as uuidv4 } from 'uuid';
import * as fs from 'fs';
import * as path from 'path';

interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

// Simple embedding using text similarity (cosine similarity on TF-IDF-like vectors)
class SimpleEmbedding {
  
  // Create a simple word frequency vector
  createVector(text: string): number[] {
    const words = text.toLowerCase()
      .replace(/[^\w\s]/g, ' ')
      .split(/\s+/)
      .filter(word => word.length > 2);
    
    const wordCounts: { [key: string]: number } = {};
    const totalWords = words.length;
    
    // Count word frequencies
    words.forEach(word => {
      wordCounts[word] = (wordCounts[word] || 0) + 1;
    });
    
    // Create a vector from top words (simple TF-IDF approximation)
    const vocab = Object.keys(wordCounts).sort();
    const vector = vocab.map(word => wordCounts[word] / totalWords);
    
    // Pad/truncate to fixed size for consistency
    const fixedSize = 100;
    while (vector.length < fixedSize) vector.push(0);
    return vector.slice(0, fixedSize);
  }
  
  // Calculate cosine similarity between two vectors
  cosineSimilarity(a: number[], b: number[]): number {
    const dotProduct = a.reduce((sum, val, i) => sum + val * (b[i] || 0), 0);
    const normA = Math.sqrt(a.reduce((sum, val) => sum + val * val, 0));
    const normB = Math.sqrt(b.reduce((sum, val) => sum + val * val, 0));
    
    if (normA === 0 || normB === 0) return 0;
    return dotProduct / (normA * normB);
  }
}

interface EnhancedDocument {
  id: string;
  content: string;
  embedding: number[];
  metadata: Record<string, any>;
}

interface EnhancedRAGResponse {
  answer: string;
  sources: Array<{
    content: string;
    metadata: Record<string, any>;
    similarity: number;
  }>;
  metadata: {
    tokensUsed?: number;
    model: string;
    retrievedChunks: number;
    searchMethod: string;
  };
}

export interface EnhancedRAGConfig {
  openRouterApiKey: string;
  chatModel?: string;
  maxResults?: number;
  chunkSize?: number;
  chunkOverlap?: number;
  storagePath?: string;
  dataPath?: string;
}

export class EnhancedRAGSystem {
  private config: Required<EnhancedRAGConfig>;
  private openRouterClient: OpenRouterClient;
  private embedding: SimpleEmbedding;
  private documents: Map<string, EnhancedDocument> = new Map();

  constructor(config: EnhancedRAGConfig) {
    this.config = {
      chatModel: 'anthropic/claude-3-haiku',
      maxResults: 5,
      chunkSize: 1000,
      chunkOverlap: 200,
      storagePath: './storage/knowledge-base.json',
      dataPath: './data',
      ...config
    };

    this.openRouterClient = new OpenRouterClient(this.config.openRouterApiKey);
    this.embedding = new SimpleEmbedding();
    
    // Auto-load existing knowledge base and data files
    this.initialize();
  }

  private async initialize(): Promise<void> {
    try {
      // Load existing knowledge base if it exists
      await this.loadKnowledgeBase();
      
      // Check if data folder has been modified since last load
      const shouldRefresh = await this.shouldRefreshFromDataFolder();
      
      // If no existing data or data folder has new files, load from data folder
      if (this.documents.size === 0 || shouldRefresh) {
        if (shouldRefresh) {
          console.log('🔍 Detected new files in data folder...');
        }
        await this.loadDataFolder();
      }
      
      console.log(`📚 Knowledge base initialized with ${this.documents.size} chunks`);
    } catch (error) {
      console.warn('⚠️ Failed to initialize knowledge base:', error);
    }
  }

  private async shouldRefreshFromDataFolder(): Promise<boolean> {
    const dataPath = this.config.dataPath;
    const storagePath = this.config.storagePath;
    
    if (!fs.existsSync(dataPath) || !fs.existsSync(storagePath)) {
      return false;
    }

    try {
      // Get the modification time of the storage file
      const storageStats = fs.statSync(storagePath);
      const storageTime = storageStats.mtime;

      // Check if any file in data folder is newer than storage
      const files = fs.readdirSync(dataPath).filter(file => 
        file.endsWith('.txt') || file.endsWith('.md')
      );

      for (const file of files) {
        const filePath = path.join(dataPath, file);
        const fileStats = fs.statSync(filePath);
        
        if (fileStats.mtime > storageTime) {
          return true; // Found a newer file
        }
      }

      return false;
    } catch (error) {
      console.warn('⚠️ Error checking file timestamps:', error);
      return false;
    }
  }

  private async loadKnowledgeBase(): Promise<void> {
    const storagePath = this.config.storagePath;
    
    if (!fs.existsSync(storagePath)) {
      return;
    }

    try {
      const data = JSON.parse(fs.readFileSync(storagePath, 'utf-8'));
      
      for (const docData of data.documents) {
        const doc: EnhancedDocument = {
          id: docData.id,
          content: docData.content,
          embedding: docData.embedding,
          metadata: docData.metadata
        };
        this.documents.set(doc.id, doc);
      }
      
      console.log(`📂 Loaded ${data.documents.length} chunks from storage`);
    } catch (error) {
      console.warn('⚠️ Failed to load knowledge base from storage:', error);
    }
  }

  private async saveKnowledgeBase(): Promise<void> {
    const storagePath = this.config.storagePath;
    
    // Ensure storage directory exists
    const storageDir = path.dirname(storagePath);
    if (!fs.existsSync(storageDir)) {
      fs.mkdirSync(storageDir, { recursive: true });
    }

    try {
      const data = {
        version: '1.0',
        createdAt: new Date().toISOString(),
        documents: Array.from(this.documents.values())
      };
      
      fs.writeFileSync(storagePath, JSON.stringify(data, null, 2));
      console.log(`💾 Saved knowledge base to ${storagePath}`);
    } catch (error) {
      console.error('❌ Failed to save knowledge base:', error);
    }
  }

  private async loadDataFolder(): Promise<void> {
    const dataPath = this.config.dataPath;
    
    if (!fs.existsSync(dataPath)) {
      console.log(`📁 Data folder ${dataPath} not found`);
      return;
    }

    const files = fs.readdirSync(dataPath).filter(file => 
      file.endsWith('.txt') || file.endsWith('.md')
    );

    if (files.length === 0) {
      console.log(`📁 No .txt or .md files found in ${dataPath}`);
      return;
    }

    // Check which files are already loaded
    const existingFiles = new Set();
    for (const doc of this.documents.values()) {
      if (doc.metadata.filename) {
        existingFiles.add(doc.metadata.filename);
      }
    }

    const newFiles = files.filter(file => !existingFiles.has(file));
    
    if (newFiles.length === 0) {
      console.log(`📚 All ${files.length} files already loaded`);
      return;
    }

    console.log(`📚 Loading ${newFiles.length} new files from data folder...`);
    
    for (const file of newFiles) {
      try {
        const filePath = path.join(dataPath, file);
        const content = fs.readFileSync(filePath, 'utf-8');
        
        await this.addDocument(content, { 
          filename: file,
          filePath,
          loadedAt: new Date().toISOString(),
          source: 'data-folder'
        });
        
        console.log(`✅ Loaded: ${file}`);
      } catch (error) {
        console.error(`❌ Failed to load ${file}:`, error);
      }
    }
    
    // Save the updated data (addDocument already saves, but let's be explicit)
    if (newFiles.length > 0) {
      await this.saveKnowledgeBase();
    }
  }

  private chunkText(text: string, documentId: string): Array<{content: string, id: string}> {
    const chunks: Array<{content: string, id: string}> = [];
    
    // First, try to split by natural boundaries (double newlines, sections)
    const paragraphs = text.split(/\n\s*\n/).filter(p => p.trim().length > 0);
    
    let chunkIndex = 0;
    let currentChunk = '';
    
    for (const paragraph of paragraphs) {
      const trimmedParagraph = paragraph.trim();
      
      // If adding this paragraph would exceed chunk size, save current chunk
      if (currentChunk.length > 0 && 
          (currentChunk.length + trimmedParagraph.length + 2) > this.config.chunkSize) {
        
        chunks.push({
          content: currentChunk.trim(),
          id: `${documentId}_chunk_${chunkIndex}`
        });
        chunkIndex++;
        currentChunk = '';
      }
      
      // Add paragraph to current chunk
      if (currentChunk.length > 0) {
        currentChunk += '\n\n' + trimmedParagraph;
      } else {
        currentChunk = trimmedParagraph;
      }
    }
    
    // Add the last chunk if it has content
    if (currentChunk.trim().length > 0) {
      chunks.push({
        content: currentChunk.trim(),
        id: `${documentId}_chunk_${chunkIndex}`
      });
    }
    
    // If we still have chunks that are too large, split them by sentences
    const finalChunks: Array<{content: string, id: string}> = [];
    for (const chunk of chunks) {
      if (chunk.content.length <= this.config.chunkSize) {
        finalChunks.push(chunk);
      } else {
        // Split large chunks by sentences
        const sentences = chunk.content.split(/[.!?]+/).filter(s => s.trim().length > 0);
        let subChunk = '';
        let subIndex = 0;
        
        for (const sentence of sentences) {
          const trimmedSentence = sentence.trim();
          if (!trimmedSentence) continue;
          
          if (subChunk.length > 0 && 
              (subChunk.length + trimmedSentence.length + 2) > this.config.chunkSize) {
            
            finalChunks.push({
              content: subChunk.trim(),
              id: `${chunk.id}_sub_${subIndex}`
            });
            subIndex++;
            subChunk = '';
          }
          
          if (subChunk.length > 0) {
            subChunk += '. ' + trimmedSentence;
          } else {
            subChunk = trimmedSentence;
          }
        }
        
        if (subChunk.trim().length > 0) {
          finalChunks.push({
            content: subChunk.trim(),
            id: `${chunk.id}_sub_${subIndex}`
          });
        }
      }
    }

    return finalChunks;
  }

  async addDocument(content: string, metadata?: Record<string, any>): Promise<string> {
    const documentId = uuidv4();
    
    // Chunk the document
    const chunks = this.chunkText(content, documentId);
    
    // Create embeddings for each chunk and store
    for (const chunk of chunks) {
      const embedding = this.embedding.createVector(chunk.content);
      
      const doc: EnhancedDocument = {
        id: chunk.id,
        content: chunk.content,
        embedding,
        metadata: {
          ...metadata,
          documentId,
          chunkId: chunk.id,
          addedAt: new Date().toISOString()
        }
      };
      
      this.documents.set(chunk.id, doc);
    }

    console.log(`Added document ${documentId} with ${chunks.length} chunks (Enhanced RAG)`);
    
    // Auto-save after adding new documents
    await this.saveKnowledgeBase();
    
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

  async query(question: string, context?: string): Promise<EnhancedRAGResponse> {
    if (this.documents.size === 0) {
      return {
        answer: "I don't have any documents in my knowledge base yet. The system should auto-load documents from the data folder on startup.",
        sources: [],
        metadata: {
          model: this.config.chatModel,
          retrievedChunks: 0,
          searchMethod: 'enhanced-semantic'
        }
      };
    }

    try {
      // Create embedding for the question
      const questionEmbedding = this.embedding.createVector(question);
      
      // Find most similar documents
      const similarities: Array<{doc: EnhancedDocument, similarity: number}> = [];
      
      for (const doc of this.documents.values()) {
        const similarity = this.embedding.cosineSimilarity(questionEmbedding, doc.embedding);
        similarities.push({ doc, similarity });
      }
      
      // Sort by similarity and take top results
      const topResults = similarities
        .sort((a, b) => b.similarity - a.similarity)
        .slice(0, this.config.maxResults)
        .filter(result => result.similarity > 0.1); // Minimum threshold

      if (topResults.length === 0) {
        return {
          answer: "I couldn't find any relevant information in my knowledge base to answer your question.",
          sources: [],
          metadata: {
            model: this.config.chatModel,
            retrievedChunks: 0,
            searchMethod: 'enhanced-semantic'
          }
        };
      }

      // Prepare sources
      const sources = topResults.map(result => ({
        content: result.doc.content,
        metadata: result.doc.metadata,
        similarity: result.similarity
      }));

      // Build context from retrieved chunks
      const retrievedContext = sources
        .map((source, index) => `[${index + 1}] ${source.content}`)
        .join('\n\n');

      // Use OpenRouter for the final response generation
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
        sources,
        metadata: {
          tokensUsed: response.usage.total_tokens,
          model: this.config.chatModel,
          retrievedChunks: sources.length,
          searchMethod: 'enhanced-semantic'
        }
      };

    } catch (error) {
      console.error('Query error:', error);
      throw error;
    }
  }

  removeDocument(documentId: string): number {
    let removedCount = 0;
    for (const [id, doc] of this.documents.entries()) {
      if (doc.metadata.documentId === documentId) {
        this.documents.delete(id);
        removedCount++;
      }
    }
    
    if (removedCount > 0) {
      this.saveKnowledgeBase(); // Auto-save after removals
    }
    
    return removedCount;
  }

  getStats(): { totalDocuments: number; totalChunks: number; storageSize: string } {
    const uniqueDocuments = new Set();
    for (const doc of this.documents.values()) {
      if (doc.metadata.documentId) {
        uniqueDocuments.add(doc.metadata.documentId);
      }
    }

    let storageSize = '0 KB';
    try {
      if (fs.existsSync(this.config.storagePath)) {
        const stats = fs.statSync(this.config.storagePath);
        storageSize = `${(stats.size / 1024).toFixed(1)} KB`;
      }
    } catch (error) {
      // Ignore storage size calculation errors
    }

    return {
      totalDocuments: uniqueDocuments.size,
      totalChunks: this.documents.size,
      storageSize
    };
  }

  // Method to refresh data from the data folder
  async refreshFromDataFolder(): Promise<void> {
    console.log('🔄 Refreshing knowledge base from data folder...');
    
    // Clear existing data
    this.documents.clear();
    
    // Reload from data folder
    await this.loadDataFolder();
    
    console.log(`✅ Refreshed! Knowledge base now has ${this.documents.size} chunks`);
  }

  // Method to clear all data
  async clearKnowledgeBase(): Promise<void> {
    this.documents.clear();
    
    try {
      if (fs.existsSync(this.config.storagePath)) {
        fs.unlinkSync(this.config.storagePath);
      }
      console.log('🗑️ Knowledge base cleared');
    } catch (error) {
      console.error('❌ Failed to clear storage file:', error);
    }
  }
}