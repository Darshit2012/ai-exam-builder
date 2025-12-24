"""
Vector Store Module
===================

Manages ChromaDB vector store for document embeddings.

Refactored and enhanced from original src/vector_store.py
"""

import chromadb
from typing import List


def create_vector_store(chunks: List[str], embeddings: List[List[float]], 
                       collection_name: str = "exam_docs"):
    """
    Creates a vector store from text chunks and their embeddings.
    
    Legacy function for backward compatibility.
    
    Args:
        chunks: The list of original text chunks.
        embeddings: The list of embeddings corresponding to the chunks.
        collection_name: Name for the collection
        
    Returns:
        The ChromaDB collection object.
    """
    # Validate inputs
    if not chunks or not embeddings:
        raise ValueError("Cannot create vector store: chunks and embeddings cannot be empty")
    
    if len(chunks) != len(embeddings):
        raise ValueError(f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings")
    
    client = chromadb.Client()
    collection = client.get_or_create_collection(collection_name)
    
    # Generate unique IDs for each chunk
    ids = [str(i) for i in range(len(chunks))]
    
    # Add the documents and their embeddings to the collection
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )
    
    return collection


class VectorStoreManager:
    """
    Enhanced vector store manager with additional features.
    
    NEW FEATURE: Better encapsulation and management
    """
    
    def __init__(self, collection_name: str = "exam_docs"):
        """
        Initialize vector store manager.
        
        Args:
            collection_name: Name for the ChromaDB collection
        """
        self.client = chromadb.Client()
        self.collection_name = collection_name
        self.collection = None
    
    def create_collection(self, chunks: List[str], embeddings: List[List[float]]):
        """
        Creates or updates the collection with new documents.
        
        Args:
            chunks: Text chunks
            embeddings: Corresponding embeddings
        """
        # Delete existing collection if it exists
        try:
            self.client.delete_collection(self.collection_name)
        except:
            pass
        
        # Create new collection
        self.collection = self.client.create_collection(self.collection_name)
        
        # Generate IDs
        ids = [str(i) for i in range(len(chunks))]
        
        # Add documents
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{'chunk_id': i} for i in range(len(chunks))]
        )
    
    def get_collection(self):
        """Returns the current collection"""
        if not self.collection:
            self.collection = self.client.get_or_create_collection(self.collection_name)
        return self.collection
    
    def query(self, query_texts: List[str], n_results: int = 3):
        """
        Queries the vector store.
        
        Args:
            query_texts: List of query strings
            n_results: Number of results to return
            
        Returns:
            Query results
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection first.")
        
        return self.collection.query(
            query_texts=query_texts,
            n_results=n_results
        )
    
    def add_documents(self, chunks: List[str], embeddings: List[List[float]]):
        """
        Adds new documents to existing collection.
        
        NEW FEATURE: Incremental document addition
        
        Args:
            chunks: New text chunks
            embeddings: Corresponding embeddings
        """
        if not self.collection:
            self.collection = self.get_collection()
        
        # Get current count for ID offset
        current_count = self.collection.count()
        
        # Generate IDs starting from current count
        ids = [str(current_count + i) for i in range(len(chunks))]
        
        # Add new documents
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{'chunk_id': current_count + i} for i in range(len(chunks))]
        )
    
    def get_document_count(self) -> int:
        """Returns number of documents in collection"""
        if not self.collection:
            return 0
        return self.collection.count()
    
    def clear_collection(self):
        """Clears all documents from collection"""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = None
        except:
            pass
