export interface Document {
  id: string;
  content: string;
  metadata?: Record<string, any>;
}

export interface DocumentChunk {
  id: string;
  content: string;
  embedding?: number[];
  documentId: string;
  metadata?: Record<string, any>;
}

export interface SimilarityResult {
  chunk: DocumentChunk;
  similarity: number;
}

export class TextChunker {
  private chunkSize: number;
  private overlap: number;

  constructor(chunkSize: number = 1000, overlap: number = 200) {
    this.chunkSize = chunkSize;
    this.overlap = overlap;
  }

  chunkText(text: string, documentId: string): DocumentChunk[] {
    const chunks: DocumentChunk[] = [];
    let start = 0;
    let chunkIndex = 0;

    while (start < text.length) {
      const end = Math.min(start + this.chunkSize, text.length);
      let chunkContent = text.slice(start, end);
      let actualEnd = end;

      // Try to end at a sentence boundary if possible
      if (end < text.length) {
        const lastSentenceEnd = Math.max(
          chunkContent.lastIndexOf('.'),
          chunkContent.lastIndexOf('!'),
          chunkContent.lastIndexOf('?')
        );
        
        if (lastSentenceEnd > chunkContent.length * 0.5) {
          chunkContent = chunkContent.slice(0, lastSentenceEnd + 1);
          actualEnd = start + lastSentenceEnd + 1;
        }
      }

      const trimmedContent = chunkContent.trim();
      
      // Only add non-empty chunks
      if (trimmedContent.length > 0) {
        chunks.push({
          id: `${documentId}_chunk_${chunkIndex}`,
          content: trimmedContent,
          documentId,
          metadata: {
            chunkIndex,
            startPosition: start,
            endPosition: actualEnd
          }
        });
        chunkIndex++;
      }

      // Ensure we always advance to avoid infinite loops
      const nextStart = actualEnd - this.overlap;
      start = Math.max(nextStart, start + Math.max(1, Math.floor(this.chunkSize / 10)));

      // Safety check to prevent infinite loops
      if (start >= text.length) break;
    }

    return chunks;
  }
}

export class VectorStore {
  private chunks: Map<string, DocumentChunk> = new Map();

  addChunk(chunk: DocumentChunk): void {
    this.chunks.set(chunk.id, chunk);
  }

  addChunks(chunks: DocumentChunk[]): void {
    chunks.forEach(chunk => this.addChunk(chunk));
  }

  getChunk(id: string): DocumentChunk | undefined {
    return this.chunks.get(id);
  }

  getAllChunks(): DocumentChunk[] {
    return Array.from(this.chunks.values());
  }

  removeChunk(id: string): boolean {
    return this.chunks.delete(id);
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

  findSimilar(queryEmbedding: number[], threshold: number = 0.7, maxResults: number = 5): SimilarityResult[] {
    const results: SimilarityResult[] = [];

    for (const chunk of this.chunks.values()) {
      if (!chunk.embedding) continue;

      const similarity = this.cosineSimilarity(queryEmbedding, chunk.embedding);
      if (similarity >= threshold) {
        results.push({ chunk, similarity });
      }
    }

    return results
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, maxResults);
  }

  private cosineSimilarity(a: number[], b: number[]): number {
    if (a.length !== b.length) {
      throw new Error('Vectors must have the same length');
    }

    let dotProduct = 0;
    let normA = 0;
    let normB = 0;

    for (let i = 0; i < a.length; i++) {
      dotProduct += a[i] * b[i];
      normA += a[i] * a[i];
      normB += b[i] * b[i];
    }

    normA = Math.sqrt(normA);
    normB = Math.sqrt(normB);

    if (normA === 0 || normB === 0) {
      return 0;
    }

    return dotProduct / (normA * normB);
  }

  size(): number {
    return this.chunks.size;
  }

  clear(): void {
    this.chunks.clear();
  }
}