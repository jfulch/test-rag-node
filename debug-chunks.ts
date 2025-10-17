import { EnhancedRAGSystem } from './src/enhanced-rag-system';
import * as fs from 'fs';
import * as path from 'path';

async function debugChunking() {
  const ragSystem = new EnhancedRAGSystem({
    openRouterApiKey: 'test' // We won't call the API
  });

  // Load nodejs document
  const nodejsContent = fs.readFileSync(path.join(__dirname, 'data/nodejs-info.txt'), 'utf-8');
  console.log('📄 Original Node.js content:');
  console.log(nodejsContent);
  console.log('\n' + '='.repeat(50) + '\n');

  await ragSystem.addDocument(nodejsContent, { filename: 'nodejs-info.txt' });

  // Check what's stored
  console.log('📦 Stored chunks:');
  let chunkIndex = 1;
  for (const [id, doc] of (ragSystem as any).documents) {
    if (doc.metadata.filename === 'nodejs-info.txt') {
      console.log(`\nChunk ${chunkIndex++} (ID: ${id}):`);
      console.log(`Content: "${doc.content}"`);
      console.log(`Length: ${doc.content.length} chars`);
    }
  }
}

debugChunking().catch(console.error);