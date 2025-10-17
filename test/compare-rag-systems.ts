import { SimpleRAGSystem } from '../src/simple-rag-system';
import { EnhancedRAGSystem } from '../src/enhanced-rag-system';
import { loadConfig } from '../src/config';

async function compareRAGSystems() {
  try {
    console.log('🔥 RAG System Comparison Test');
    console.log('==============================\n');

    const config = loadConfig();

    // Initialize both systems
    console.log('🛠️  Initializing RAG systems...');
    const simpleRAG = new SimpleRAGSystem({
      openRouterApiKey: config.openRouterApiKey,
      chatModel: config.defaultChatModel,
      maxResults: 3
    });

    const enhancedRAG = new EnhancedRAGSystem({
      openRouterApiKey: config.openRouterApiKey,
      chatModel: config.defaultChatModel,
      maxResults: 3
    });

    // Add the same documents to both systems
    console.log('📄 Loading sample documents...');
    
    const fs = require('fs');
    const path = require('path');
    
    const sampleFiles = [
      './data/nodejs-info.txt',
      './data/typescript-info.txt'
    ];

    for (const filename of sampleFiles) {
      const filePath = path.resolve(filename);
      if (fs.existsSync(filePath)) {
        const content = fs.readFileSync(filePath, 'utf-8');
        const metadata = { filename: path.basename(filename) };
        
        await simpleRAG.addDocument(content, metadata);
        await enhancedRAG.addDocument(content, metadata);
      }
    }

    console.log('✅ Documents loaded in both systems\n');

    // Test queries that demonstrate the difference
    const testQueries = [
      "What is Node.js?",           // Should fail in simple, work in llama
      "nodejs benefits",            // Should work in both
      "server-side JavaScript",     // Should work better in llama
      "TypeScript advantages"       // Should work in both
    ];

    for (const query of testQueries) {
      console.log(`\n🔍 Testing Query: "${query}"`);
      console.log('─'.repeat(50));

      try {
        // Test Simple RAG
        console.log('\n📊 Simple RAG (Keyword Search):');
        const simpleStart = Date.now();
        const simpleResponse = await simpleRAG.query(query);
        const simpleTime = Date.now() - simpleStart;
        
        console.log(`⏱️  Time: ${simpleTime}ms`);
        console.log(`📈 Retrieved: ${simpleResponse.metadata.retrievedChunks} chunks`);
        console.log(`💬 Answer: ${simpleResponse.answer.substring(0, 200)}${simpleResponse.answer.length > 200 ? '...' : ''}`);

      } catch (error) {
        console.log(`❌ Simple RAG Error: ${error instanceof Error ? error.message : error}`);
      }

      try {
        // Test Enhanced RAG
        console.log('\n🚀 Enhanced RAG (Semantic Search):');
        const enhancedStart = Date.now();
        const enhancedResponse = await enhancedRAG.query(query);
        const enhancedTime = Date.now() - enhancedStart;
        
        console.log(`⏱️  Time: ${enhancedTime}ms`);
        console.log(`📈 Retrieved: ${enhancedResponse.metadata.retrievedChunks} chunks`);
        console.log(`🎯 Best similarity: ${enhancedResponse.sources[0]?.similarity?.toFixed(3) || 'N/A'}`);
        console.log(`💬 Answer: ${enhancedResponse.answer.substring(0, 200)}${enhancedResponse.answer.length > 200 ? '...' : ''}`);

      } catch (error) {
        console.log(`❌ Enhanced RAG Error: ${error instanceof Error ? error.message : error}`);
      }

      console.log('\n' + '='.repeat(70));
    }

    console.log('\n🎯 Comparison Complete!');
    console.log('💡 Notice how Enhanced RAG can find relevant content even when exact keywords don\'t match!');
    console.log('🔍 The Enhanced RAG uses semantic similarity to understand meaning, not just word matching!');
    console.log('⭐ Similarity scores show how confident the system is about each match!');

  } catch (error) {
    console.error('❌ Test failed:', error);
  }
}

// Run the comparison
if (require.main === module) {
  compareRAGSystems().catch(console.error);
}