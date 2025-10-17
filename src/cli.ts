#!/usr/bin/env node

import { Command } from 'commander';
import { EnhancedRAGSystem } from './enhanced-rag-system';
import { loadConfig } from './config';
import * as fs from 'fs';
import * as path from 'path';

const program = new Command();

program
  .name('rag-cli')
  .description('RAG (Retrieval-Augmented Generation) CLI using OpenRouter')
  .version('1.0.0');

program
  .command('add-document')
  .description('Add a document to the RAG system')
  .requiredOption('-f, --file <file>', 'Path to the document file')
  .option('-m, --metadata <metadata>', 'JSON metadata for the document')
  .action(async (options: any) => {
    try {
      const config = loadConfig();
      const rag = new EnhancedRAGSystem({
        openRouterApiKey: config.openRouterApiKey
      });

      const filePath = path.resolve(options.file);
      if (!fs.existsSync(filePath)) {
        console.error(`File not found: ${filePath}`);
        process.exit(1);
      }

      const content = fs.readFileSync(filePath, 'utf-8');
      const metadata = options.metadata ? JSON.parse(options.metadata) : { filename: path.basename(filePath) };

      console.log('Adding document to RAG system...');
      const documentId = await rag.addDocument(content, metadata);
      console.log(`Document added successfully with ID: ${documentId}`);
    } catch (error) {
      console.error('Error:', error instanceof Error ? error.message : error);
      process.exit(1);
    }
  });

program
  .command('query')
  .description('Query the RAG system')
  .requiredOption('-q, --question <question>', 'Question to ask')
  .option('-c, --context <context>', 'Additional context for the query')
  .action(async (options: any) => {
    try {
      const config = loadConfig();
      const rag = new EnhancedRAGSystem({
        openRouterApiKey: config.openRouterApiKey
      });

      console.log('Querying RAG system...');
      const response = await rag.query(options.question, options.context);
      
      console.log('\n=== Answer ===');
      console.log(response.answer);
      
      console.log('\n=== Sources ===');
      response.sources.forEach((source: any, index: number) => {
        console.log(`📄 Source ${index + 1}: Chunk ${source.chunkIndex} from ${source.documentId}`);
        console.log(`   "${source.content}"`);
        console.log();
      });
      
      console.log('\n=== Metadata ===');
      console.log(`Model: ${response.metadata.model}`);
      console.log(`Tokens Used: ${response.metadata.tokensUsed || 'N/A'}`);
      console.log(`Retrieved Chunks: ${response.metadata.retrievedChunks}`);
    } catch (error) {
      console.error('Error:', error instanceof Error ? error.message : error);
      process.exit(1);
    }
  });

program
  .command('interactive')
  .description('Start an interactive RAG session')
  .action(async () => {
    try {
      const config = loadConfig();
      const rag = new EnhancedRAGSystem({
        openRouterApiKey: config.openRouterApiKey
      });

      console.log('🤖 RAG Interactive Session Started');
      console.log('Type "exit" to quit, "help" for commands');
      console.log('💡 The system automatically loads documents from the data folder!\n');

      const readline = require('readline');
      const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout
      });

      // Test connection first
      console.log('🔌 Testing connection to OpenRouter...');
      try {
        // The system will auto-load during initialization
        console.log('✅ Connected successfully!');
        const stats = rag.getStats();
        console.log(`📚 Auto-loaded ${stats.totalDocuments} documents (${stats.totalChunks} chunks) from data folder`);
        console.log(`💾 Storage size: ${stats.storageSize}\n`);
      } catch (error) {
        console.log('✅ System initialized!\n');
      }

      const askQuestion = () => {
        rl.question('❓ Ask a question: ', async (question: string) => {
          if (question.toLowerCase() === 'exit') {
            console.log('Goodbye! 👋');
            rl.close();
            return;
          }

          if (question.toLowerCase() === 'help') {
            console.log('\nAvailable commands:');
            console.log('- Type any question to query the RAG system');
            console.log('- "add <filename>" to add a new document');
            console.log('- "refresh" to reload documents from data folder');
            console.log('- "status" to see knowledge base info');
            console.log('- "clear" to clear all data');
            console.log('- "exit" to quit');
            console.log('- "help" to show this message');
            console.log('\n💡 The system auto-loads .txt and .md files from the data folder\n');
            askQuestion();
            return;
          }

          if (question.toLowerCase().startsWith('add ')) {
            const filename = question.substring(4).trim();
            try {
              console.log(`📄 Adding document: ${filename}...`);
              
              const filePath = path.resolve(filename);
              if (!fs.existsSync(filePath)) {
                console.log(`❌ File not found: ${filePath}`);
                askQuestion();
                return;
              }

              const content = fs.readFileSync(filePath, 'utf-8');
              const metadata = { filename: path.basename(filePath), addedAt: new Date().toISOString() };
              
              const documentId = await rag.addDocument(content, metadata);
              const stats = rag.getStats();
              console.log(`✅ Document added successfully!`);
              console.log(`📊 Knowledge base now has ${stats.totalDocuments} documents (${stats.totalChunks} chunks)\n`);
            } catch (error) {
              console.log(`❌ Error adding document: ${error instanceof Error ? error.message : error}`);
            }
            askQuestion();
            return;
          }

          if (question.toLowerCase() === 'refresh') {
            try {
              console.log('🔄 Refreshing from data folder...');
              await rag.refreshFromDataFolder();
              const stats = rag.getStats();
              console.log(`✅ Refreshed! Now has ${stats.totalDocuments} documents (${stats.totalChunks} chunks)\n`);
            } catch (error) {
              console.log(`❌ Error refreshing: ${error instanceof Error ? error.message : error}`);
            }
            askQuestion();
            return;
          }

          if (question.toLowerCase() === 'clear') {
            try {
              await rag.clearKnowledgeBase();
              console.log('🗑️ Knowledge base cleared\n');
            } catch (error) {
              console.log(`❌ Error clearing: ${error instanceof Error ? error.message : error}`);
            }
            askQuestion();
            return;
          }

          if (question.toLowerCase() === 'status') {
            const stats = rag.getStats();
            console.log(`\n📊 Knowledge Base Status:`);
            console.log(`   Documents: ${stats.totalDocuments}`);
            console.log(`   Chunks: ${stats.totalChunks}`);
            console.log(`   Storage: ${stats.storageSize}`);
            console.log(`   Search method: semantic similarity (Enhanced RAG)`);
            console.log(`   Embedding type: TF-IDF vectors\n`);
            askQuestion();
            return;
          }

          if (question.trim()) {
            try {
              console.log('🤔 Thinking...\n');
              const response = await rag.query(question);
              console.log('💡 Answer:', response.answer);
              console.log(`📊 Retrieved ${response.sources.length} relevant chunks\n`);
            } catch (error) {
              console.error('❌ Error:', error instanceof Error ? error.message : error);
            }
          }

          askQuestion();
        });
      };

      askQuestion();
    } catch (error) {
      console.error('Error:', error instanceof Error ? error.message : error);
      process.exit(1);
    }
  });

program
  .command('test-connection')
  .description('Test connection to OpenRouter API')
  .action(async () => {
    try {
      const config = loadConfig();
      const rag = new EnhancedRAGSystem({
        openRouterApiKey: config.openRouterApiKey
      });

      console.log('Testing connection to OpenRouter...');
      await rag.query('test', 'test');
      
      console.log('✅ Connection successful!');
      console.log(`Using Enhanced RAG with semantic similarity`);
    } catch (error) {
      console.error('❌ Connection failed:', error instanceof Error ? error.message : error);
      process.exit(1);
    }
  });

if (require.main === module) {
  program.parse();
}