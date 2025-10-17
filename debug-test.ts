import { EnhancedRAGSystem } from './src/enhanced-rag-system';
import * as fs from 'fs';
import * as path from 'path';

async function testRAG() {
  const ragSystem = new EnhancedRAGSystem({
    openRouterApiKey: process.env.OPENROUTER_API_KEY!
  });

  // Load nodejs document
  const nodejsContent = fs.readFileSync(path.join(__dirname, 'data/nodejs-info.txt'), 'utf-8');
  await ragSystem.addDocument(nodejsContent, { filename: 'nodejs-info.txt' });

  // Test query
  console.log('🔍 Testing "What is Node.js?" query...\n');
  const result = await ragSystem.query('What is Node.js?');
  
  console.log('✅ Result:');
  console.log('Answer:', result.answer);
  console.log('Sources found:', result.sources.length);
  console.log('Metadata:', result.metadata);
}

testRAG().catch(console.error);