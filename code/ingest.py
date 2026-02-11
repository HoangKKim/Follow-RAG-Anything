import asyncio
import os
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc
from dotenv import load_dotenv

from raganything.utils import (
    separate_content
)
load_dotenv()

class DataIngestion:
    def __init__(self):
        self.API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
        self.BASE_URL = os.getenv("AZURE_OPENAI_BASE_URL")
        self.API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
        self.EMBED_MODEL = os.getenv("AZURE_OPENAI_API_EMBEDDING_MODEL")
        self.LLM_MODEL = os.getenv("AZURE_OPENAI_API_LLM_MODEL")

        self.config = self._congfig_RAG()
        self.rag = self._init_RAG()
        self.output_dir = "./output_1"

    def _congfig_RAG(self):
        return RAGAnythingConfig(
            working_dir="./rag_storage_1",
            parser="docling",
            parse_method="auto",
            enable_image_processing=False,
            enable_table_processing=False,
            enable_equation_processing=False,
        )

    def _init_RAG(self):
        def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return openai_complete_if_cache(
                model=self.LLM_MODEL,
                prompt=prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                use_azure=True,
                api_key=self.API_KEY,
                base_url=self.BASE_URL,
                api_version=self.API_VERSION,
                **kwargs,
            )
        
        def vision_model_func(
            self,
            prompt,
            system_prompt=None,
            history_messages=[],
            image_data=None,
            messages=None,
            **kwargs,
        ):
            if messages:
                return openai_complete_if_cache(
                    model=self.LLM_MODEL,
                    prompt="",
                    messages=messages,
                    use_azure=True,
                    api_key=self.API_KEY,
                    base_url=self.BASE_URL,
                    api_version=self.API_VERSION,
                    **kwargs,
                )

            if image_data:
                return openai_complete_if_cache(
                    model=self.LLM_MODEL,
                    prompt="",
                    messages=[
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_data}"
                                },
                            },
                        ]}
                    ],
                    use_azure=True,
                    api_key=self.API_KEY,
                    base_url=self.BASE_URL,
                    api_version=self.API_VERSION,
                    **kwargs,
                )

            return self.llm_model_func(prompt, system_prompt, history_messages, **kwargs)
    
        def _build_embedding_func():
            async def embed_wrapper(texts):
                import numpy as np
                
                # Ensure texts is a list
                if isinstance(texts, str):
                    texts = [texts]
                
                # Import OpenAI client
                from openai import AsyncAzureOpenAI
                
                # Create Azure OpenAI client
                client = AsyncAzureOpenAI(
                    api_key=self.API_KEY,
                    api_version=self.API_VERSION,
                    azure_endpoint=self.BASE_URL,
                )
                
                # Get embeddings directly from Azure OpenAI
                response = await client.embeddings.create(
                    input=texts,
                    model=self.EMBED_MODEL,
                )
                
                # Extract embeddings from response and convert to numpy array
                embeddings = [item.embedding for item in response.data]
                
                # Convert to numpy array (required by LightRAG)
                return np.array(embeddings)
            
            return EmbeddingFunc(
                embedding_dim=3072,
                max_token_size=8192,
                func=embed_wrapper,
            )

        return RAGAnything(
            config=self.config,
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=_build_embedding_func(),
        )
    
    async def ingest_data(self, file_path):
        """
        Docstring for ingest_data
            - self: Description
            - file_path: Description
        """

        # Step1: parse document and get content list and doc id
        content_list, content_based_doc_id = await self.rag.parse_document(
            file_path, 
            output_dir = self.output_dir, 
            parse_method = "auto", 
            display_stats = True, 
            kwargs = {}
        )

        # Step1.1: separate text content (str) and multimodal content (list of dict)
        text_content, multimodal_items = separate_content(content_list)

        # Step2: Process content
        # a. Process text

        return content_list, content_based_doc_id
    
    
if __name__ == "__main__":
    ingestion = DataIngestion()
    asyncio.run(ingestion.ingest_data("data/basic-text.pdf"))





    