from base import Agent
from execution_pipeline import main
import re
import random
from base import Agent
from colorama import Fore, Style
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import warnings
from transformers import logging as transformers_logging
import numpy as np
import math

from utils import RAG, strip_all_lines
from huggingface_hub import login
login("hf_xxxxxxxx")

access_token = "hf_xxxxxxxx"

#model = AutoModel.from_pretrained("private/model", token=access_token)

# Ignore warning messages from transformers
warnings.filterwarnings("ignore")
transformers_logging.set_verbosity_error()

class ClassificationAgent(Agent):
    """
    An agent that classifies text into one of the labels in the given label set.
    """
    def __init__(self, config: dict) -> None:
        """
        Initialize the local model
        """
        super().__init__(config)
        self.llm_config = config
        if config['use_8bit']:
            quantization_config = BitsAndBytesConfig(
                #load_in_8bit=True,
                load_in_4bit=True,
                load_in_8bit=False,
                llm_int8_threshold=6.0,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4',
                llm_int8_has_fp16_weight=False
            )
            self.llms = [
                AutoModelForCausalLM.from_pretrained(llm["model_name"], quantization_config=quantization_config, device_map=config["device"], token=access_token) 
                for llm in config["llms"]
            ]
            #self.model = AutoModelForCausalLM.from_pretrained(
            #    config["model_name"],
            #    quantization_config=quantization_config,
            #    device_map=config["device"]
            #)
        else:
            self.llms = [
                AutoModelForCausalLM.from_pretrained(llm["model_name"], torch_dtype=torch.float16, device_map=config["device"], token=access_token) 
                for llm in config["llms"]
            ]
            #self.model = AutoModelForCausalLM.from_pretrained(
            #    config["model_name"],
            #    torch_dtype=torch.float16,
            #    device_map=config["device"]
            #)
        self.seed = config["seed"]
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.method = config["agent_name"]
        self.warmup_steps = config["warmup_steps"]
        self.UCB_para = 8.22
        self.R0 = 0
        self.R1 = 0
        self.N0 = 0
        self.N1 = 0
        self.start_counting_steps = config["start_counting_steps"]
        self.start_UCB_steps = 1200
        self.rag_size = 0
        self.rag_warmup_size = config["rag_warmup_size"]
        #self.llms = [get_llm(llm["series"], llm["model_name"]) for llm in config["llms"]]
        #self.tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        self.tokenizers = [
            AutoTokenizer.from_pretrained(llm["model_name"]) 
            for llm in config["llms"]
        ]
        self.llm_names = [llm["model_name"] for llm in config["llms"]]
        self.K = len(self.llms)  # number of agents
        self.S = np.zeros(self.K)  # sum of rewards for each arm
        self.F = np.zeros(self.K)  # sum of (1 - reward)s for each arm
        self.cur_arm = 0
        self.total_steps = 0
        self.rag = RAG(config["Classification_rag"])
        # Save the streaming inputs and outputs for iterative improvement
        self.inputs = list()
        self.self_outputs = list()
        #self.model.eval()
        for model in self.llms:
            model.eval()

    def update(self, correctness: bool) -> bool:
        """
        Update the agent based on the correctness of its output.
        """
        if self.cur_arm == 0 and self.total_steps > self.start_counting_steps:
            self.N0 = self.N0 + 1
        if self.cur_arm == 1 and self.total_steps > self.start_counting_steps:
            self.N1 = self.N1 + 1
        
        if correctness:
            question = self.inputs[-1]
            answer = self.self_outputs[-1]
            chunk = self.get_shot_template().format(question=question, answer=answer)
            self.rag.insert(key=question, value=chunk)
            self.rag_size = self.rag_size + 1
            if self.cur_arm == 0 and self.total_steps > self.start_counting_steps:
                self.R0 = self.R0 + 1
            if self.cur_arm == 1 and self.total_steps > self.start_counting_steps:
                self.R1 = self.R1 + 1
            return True
        return False

    def pull_rr(self) -> int:
        self.cur_arm = (self.cur_arm + 1) % self.K
        return self.cur_arm
    
    def pull_UCB(self) -> int:
        I_0 = (self.R0 / self.N0) + (self.UCB_para / math.sqrt(self.N0))
        I_1 = (self.R1 / self.N1) + (self.UCB_para / math.sqrt(self.N1))
        if I_0 >= I_1:
            self.cur_arm = 0
        else:
            self.cur_arm = 1
        return self.cur_arm
    
    def generate_response_arm(self, messages: list,arm) -> str:
        """
        Generate a response using the local model.
        """
        text_chat = self.tokenizers[arm].apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizers[arm]([text_chat], return_tensors="pt").to(self.llms[arm].device)

        generated_ids = self.llms[arm].generate(
            **model_inputs,
            max_new_tokens=self.llm_config["max_tokens"],
            do_sample=False
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return self.tokenizers[arm].batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    @staticmethod
    def get_system_prompt() -> str:
        system_prompt = """\
        Act as a professional medical doctor that can diagnose the patient based on the patient profile.
        Provide your diagnosis in the following format: <number>. <diagnosis>""".strip()
        return strip_all_lines(system_prompt)

    @staticmethod
    def get_zeroshot_prompt(
        option_text: str,
        text: str
    ) -> str:
        prompt = f"""\
        Act as a medical doctor and diagnose the patient based on the following patient profile:

        {text}

        All possible diagnoses for you to choose from are as follows (one diagnosis per line, in the format of <number>. <diagnosis>):
        {option_text}

        Now, directly provide the diagnosis for the patient in the following format: <number>. <diagnosis>""".strip()
        return strip_all_lines(prompt)

    @staticmethod
    def get_shot_template() -> str:
        prompt = f"""\
        {{question}}
        Diagnosis: {{answer}}"""
        return strip_all_lines(prompt)

    @staticmethod
    def get_fewshot_template(
        option_text: str,
        text: str,
    ) -> str:
        prompt = f"""\
        Act as a medical doctor and diagnose the patient based on the provided patient profile.
        
        All possible diagnoses for you to choose from are as follows (one diagnosis per line, in the format of <number>. <diagnosis>):
        {option_text}

        Here are some example cases.
        
        {{fewshot_text}}
        
        Now it's your turn.
        
        {text}        
        
        Now provide the diagnosis for the patient in the following format: <number>. <diagnosis>"""
        return strip_all_lines(prompt)

    def __call__(
        self,
        label2desc: dict[str, str],
        text: str
    ) -> str:
        self.reset_log_info()
        option_text = '\n'.join([f"{str(k)}. {v}" for k, v in label2desc.items()])
        system_prompt = self.get_system_prompt()
        prompt_zeroshot = self.get_zeroshot_prompt(option_text, text)
        prompt_fewshot = self.get_fewshot_template(option_text, text)

        shots = self.rag.retrieve(query=text, top_k=self.rag.top_k) if (self.rag.insert_acc > 0) else []
        if len(shots):
            fewshot_text = "\n\n\n".join(shots).replace("\\", "\\\\")
            try:
                prompt = re.sub(pattern=r"\{fewshot_text\}", repl=fewshot_text, string=prompt_fewshot)
            except Exception as e:
                error_msg = f"Error ```{e}``` caused by these shots. Using the zero-shot prompt."
                print(Fore.RED + error_msg + Fore.RESET)
                prompt = prompt_zeroshot
        else:
            print(Fore.YELLOW + "No RAG shots found. Using zeroshot prompt." + Fore.RESET)
            prompt = prompt_zeroshot
        
        
        if self.total_steps < self.start_UCB_steps:
            arm = self.pull_rr()
        else:
            arm = self.pull_UCB()

        if self.rag_size < self.rag_warmup_size: #and self.llm_config["llms"][arm]["model_name"] == "Qwen/Qwen2.5-7B-Instruct":
            prompt = prompt_zeroshot

        #llm = self.llms[arm]
        #tokenizer = self.tokenizers[arm]

        if self.llm_config["llms"][arm]["model_name"] == "google/gemma-2-9b-it":
            messages = [
            #{"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]

        torch.cuda.empty_cache()

        response = self.generate_response_arm(messages,arm)
        nums = re.findall(pattern=r"(\d+)\.", string=response)
        if len(nums) == 0:
            arm = self.pull_rr()
            if self.rag_size < self.rag_warmup_size and self.llm_config["llms"][arm]["model_name"] == "Qwen/Qwen2.5-7B-Instruct":
                prompt = prompt_zeroshot
            if self.llm_config["llms"][arm]["model_name"] == "google/gemma-2-9b-it":
                messages = [
                #{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
                ]
            else:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
            torch.cuda.empty_cache()
            response = self.generate_response_arm(messages,arm)
            arm = self.pull_rr()###

        prediction = self.extract_label(response, label2desc)
        
        self.update_log_info(log_data={
            "num_input_tokens": len(self.tokenizers[arm].encode(system_prompt + prompt)),
            "num_output_tokens": len(self.tokenizers[arm].encode(response)),
            "num_shots": str(len(shots)),
            "input_pred": prompt,
            "output_pred": response,
        })
        self.inputs.append(text)
        self.self_outputs.append(f"{str(prediction)}. {label2desc[int(prediction)]}")
        self.total_steps = self.total_steps + 1
        return prediction

    @staticmethod
    def extract_label(pred_text: str, label2desc: dict[str, str]) -> str:
        numbers = re.findall(pattern=r"(\d+)\.", string=pred_text)
        if len(numbers) == 1:
            number = numbers[0]
            if int(number) in label2desc:
                prediction = number
            else:
                print(Fore.RED + f"Prediction {pred_text} not found in the label set. Randomly select one." + Style.RESET_ALL)
                prediction = random.choice(list(label2desc.keys()))
        else:
            if len(numbers) > 1:
                print(Fore.YELLOW + f"Extracted numbers {numbers} is not exactly one. Select the first one." + Style.RESET_ALL)
                prediction = numbers[0]
                #print(Fore.YELLOW + f"Extracted numbers {numbers} is not exactly one. Select the second one." + Style.RESET_ALL)
                #prediction = numbers[1]
            else:
                print(Fore.RED + f"Prediction {pred_text} has no extracted numbers. Randomly select one." + Style.RESET_ALL)
                prediction = random.choice(list(label2desc.keys()))
        return str(prediction)

class SQLGenerationAgent(Agent):
    """
    An agent that generates SQL code based on the given table schema and the user query.
    """

    def __init__(self, config: dict) -> None:
        """
        Initialize the local model
        """
        super().__init__(config)
        self.llm_config = config
        if config['use_8bit']:
            quantization_config = BitsAndBytesConfig(
                #load_in_8bit=True,
                load_in_4bit=True,
                load_in_8bit=False,
                llm_int8_threshold=6.0,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4',
                llm_int8_has_fp16_weight=False
            )
            self.llms = [
                AutoModelForCausalLM.from_pretrained(llm["model_name"], quantization_config=quantization_config, device_map=config["device"], token=access_token) 
                for llm in config["llms"]
            ]
            #self.model = AutoModelForCausalLM.from_pretrained(
            #    config["model_name"],
            #    quantization_config=quantization_config,
            #    device_map=config["device"]
            #)
        else:
            self.llms = [
                AutoModelForCausalLM.from_pretrained(llm["model_name"], torch_dtype=torch.float16, device_map=config["device"], token=access_token) 
                for llm in config["llms"]
            ]
            #self.model = AutoModelForCausalLM.from_pretrained(
            #    config["model_name"],
            #    torch_dtype=torch.float16,
            #    device_map=config["device"]
            #)
        self.seed = config["seed"]
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.method = config["agent_name"]
        self.warmup_steps = config["warmup_steps"]
        self.UCB_para = 8.22
        self.R0 = 0
        self.R1 = 0
        self.N0 = 0
        self.N1 = 0
        self.start_counting_steps = config["start_counting_steps"]
        self.start_UCB_steps = 1100
        self.rag_size = 0
        self.rag_warmup_size = config["rag_warmup_size"]
        #self.llms = [get_llm(llm["series"], llm["model_name"]) for llm in config["llms"]]
        #self.tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        self.tokenizers = [
            AutoTokenizer.from_pretrained(llm["model_name"]) 
            for llm in config["llms"]
        ]
        self.llm_names = [llm["model_name"] for llm in config["llms"]]
        self.K = len(self.llms)  # number of agents
        self.S = np.zeros(self.K)  # sum of rewards for each arm
        self.F = np.zeros(self.K)  # sum of (1 - reward)s for each arm
        self.cur_arm = 1
        self.total_steps = 0
        self.rag = RAG(config["SQL_rag"])
        # Save the streaming inputs and outputs for iterative improvement
        self.inputs = list()
        self.self_outputs = list()
        #self.model.eval()
        for model in self.llms:
            model.eval()

    def update(self, correctness: bool) -> bool:
        """
        Update the agent based on the correctness of its output.
        """
        if self.cur_arm == 0 and self.total_steps > self.start_counting_steps:
            self.N0 = self.N0 + 1
        if self.cur_arm == 1 and self.total_steps > self.start_counting_steps:
            self.N1 = self.N1 + 1
        
        if correctness:
            question = self.inputs[-1]
            answer = self.self_outputs[-1]
            chunk = self.get_shot_template().format(question=question, answer=answer)
            self.rag.insert(key=question, value=chunk)
            self.rag_size = self.rag_size + 1
            if self.cur_arm == 0 and self.total_steps > self.start_counting_steps:
                self.R0 = self.R0 + 1
            if self.cur_arm == 1 and self.total_steps > self.start_counting_steps:
                self.R1 = self.R1 + 1
            return True
        return False

    def pull_rr(self) -> int:
        self.cur_arm = (self.cur_arm + 1) % self.K
        return self.cur_arm
    
    def pull_UCB(self) -> int:
        I_0 = (self.R0 / self.N0) + (self.UCB_para / math.sqrt(self.N0))
        I_1 = (self.R1 / self.N1) + (self.UCB_para / math.sqrt(self.N1))
        if I_0 >= I_1:
            self.cur_arm = 0
        else:
            self.cur_arm = 1
        return self.cur_arm
    
    def generate_response_arm(self, messages: list,arm) -> str:
        """
        Generate a response using the local model.
        """
        text_chat = self.tokenizers[arm].apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizers[arm]([text_chat], return_tensors="pt").to(self.llms[arm].device)

        generated_ids = self.llms[arm].generate(
            **model_inputs,
            max_new_tokens=self.llm_config["max_tokens"],
            do_sample=False
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return self.tokenizers[arm].batch_decode(generated_ids, skip_special_tokens=True)[0]

    @staticmethod
    def get_system_prompt() -> str:
        system_prompt = """\
        Act as a professional programmer.
        You will be given a table schema and a user query, and you need to generate the correct SQL code to answer the user query in the following format:
        ```sql\n<your_SQL_code>\n```"""
        return strip_all_lines(system_prompt)

    @staticmethod
    def get_zeroshot_prompt(table_schema: str, user_query: str) -> str:
        prompt = f"""\
        {table_schema}
        
        -- Using valid SQLite, answer the following question for the tables provided above.
        -- Question: {user_query}
        
        Now, generate the correct SQL code directly in the following format:
        ```sql\n<your_SQL_code>\n```"""
        return strip_all_lines(prompt)

    @staticmethod
    def get_shot_template() -> str:
        prompt = f"""\
        Question: {{question}}
        {{answer}}"""
        return strip_all_lines(prompt)

    @staticmethod
    def get_fewshot_template(table_schema: str, user_query: str) -> str:
        prompt = f"""\
        You are performing the text-to-SQL task. Here are some examples:
        
        {{fewshot_text}}
        
        Now it's your turn.
        
        -- SQL schema: {table_schema}
        -- Using valid SQLite, answer the following question for the SQL schema provided above.
        -- Question: {user_query}
        
        Now, generate the correct SQL code directly in the following format:
        ```sql\n<your_SQL_code>\n```"""
        return strip_all_lines(prompt)

    def __call__(
        self,
        table_schema: str,
        user_query: str
    ) -> str:
        self.reset_log_info()
        prompt_zeroshot = self.get_zeroshot_prompt(table_schema, user_query)
        prompt_fewshot = self.get_fewshot_template(table_schema, user_query)
        
        shots = self.rag.retrieve(query=user_query, top_k=self.rag.top_k) if (self.rag.insert_acc > 0) else []
        if len(shots):
            fewshot_text = "\n\n\n".join(shots).replace("\\", "\\\\")
            try:
                prompt = re.sub(pattern=r"\{fewshot_text\}", repl=fewshot_text, string=prompt_fewshot)
            except Exception as e:
                error_msg = f"Error ```{e}``` caused by these shots. Using the zero-shot prompt."
                print(Fore.RED + error_msg + Style.RESET_ALL)
                prompt = prompt_zeroshot
        else:
            print(Fore.YELLOW + "No RAG shots found. Using zeroshot prompt." + Fore.RESET)
            prompt = prompt_zeroshot

        if self.total_steps < self.start_UCB_steps:
            arm = self.pull_rr()
        else:
            arm = self.pull_UCB()

        #if self.rag_size < self.rag_warmup_size: #and self.llm_config["llms"][arm]["model_name"] == "Qwen/Qwen2.5-7B-Instruct":
        #    prompt = prompt_zeroshot
        
        
        if self.llm_config["llms"][arm]["model_name"] == "google/gemma-2-9b-it":
            messages = [
            #{"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
            ]
        else:
            messages = [
                {"role": "system", "content": self.get_system_prompt()},
                {"role": "user", "content": prompt}
            ]

        torch.cuda.empty_cache()

        pred_text = self.generate_response_arm(messages,arm)

        pat = r"```sql([\s\S]*?)```"
        mat = re.search(pat, pred_text)

        #nums = re.findall(pattern=r"(\d+)\.", string=pred_text)
        if not mat:
            arm = self.pull_rr()
            #if self.rag_size < self.rag_warmup_size:
            #    prompt = prompt_zeroshot
            if self.llm_config["llms"][arm]["model_name"] == "google/gemma-2-9b-it":
                messages = [
                #{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
                ]
            else:
                messages = [
                    {"role": "system", "content": self.get_system_prompt()},
                    {"role": "user", "content": prompt}
                ]
            torch.cuda.empty_cache()
            pred_text = self.generate_response_arm(messages,arm)
            arm = self.pull_rr()###

        sql_code = self.parse_sql(pred_text)
        
        self.update_log_info(log_data={
            "num_input_tokens": len(self.tokenizers[arm].encode(self.get_system_prompt() + prompt)),
            "num_output_tokens": len(self.tokenizers[arm].encode(pred_text)),
            "num_shots": str(len(shots)),
            "input_pred": prompt,
            "output_pred": pred_text,
        })

        self.inputs.append(user_query)
        self.self_outputs.append(f"```sql\n{sql_code}\n```")
        self.total_steps = self.total_steps + 1
        return sql_code

    @staticmethod
    def parse_sql(pred_text: str) -> str:
        """
        Parse the SQL code from the LLM's response.
        """
        pattern = r"```sql([\s\S]*?)```"
        match = re.search(pattern, pred_text)
        if match:
            sql_code = match.group(1)
            sql_code = sql_code.strip()
            return sql_code
        else:
            print(Fore.RED + "No SQL code found in the response" + Style.RESET_ALL)
            sql_code = pred_text
        return sql_code
        
if __name__ == "__main__":
    from argparse import ArgumentParser
    from execution_pipeline import main

    parser = ArgumentParser()
    parser.add_argument('--bench_name', type=str, required=True)
    #parser.add_argument('--model_name', type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--use_8bit', action='store_true')
    parser.add_argument('--output_path', type=str, default=None, help='path to save csv file for kaggle submission')
    parser.add_argument('--use_wandb', action='store_true')
    args = parser.parse_args()

    if args.bench_name.startswith("classification"):
        max_tokens = 16
        agent_name = ClassificationAgent
    elif args.bench_name.startswith("sql_generation"):
        max_tokens = 512
        agent_name = SQLGenerationAgent
    else:
        raise ValueError(f"Invalid benchmark name: {args.bench_name}")
    # Classification: Medical diagnosis; SQL generation: Text-to-SQL
    bench_cfg = {
        'bench_name': args.bench_name,
        'output_path': args.output_path
    }
    llm_config = {
        'seed': 42,
        'agent_name':"ma_rr",
        'warmup_steps': 0,
        'start_counting_steps': 10,
        'start_UCB_steps': 1200,
        'rag_warmup_size': 34,
        #'model_name': args.model_name,
        "llms": [
            {"series": "Qwen", "model_name": "Qwen/Qwen2.5-7B-Instruct","temperature": 0.0,"max_tokens": 16},
            #{"series": "meta-llama", "model_name": "meta-llama/Llama-3.1-8B-Instruct","temperature": 0.0,"max_tokens": 16},
            {"series": "google", "model_name": "google/gemma-2-9b-it","temperature": 0.0,"max_tokens": 16}#,
            #{"series": "Qwen", "model_name": "Qwen/Qwen2.5-7B-Instruct","temperature": 0.0,"max_tokens": 16}
            #{"series": "meta-llama", "model_name": "meta-llama/Llama-3.1-8B-Instruct","temperature": 0.0,"max_tokens": 16}
            #{"series": "prince-canuma", "model_name": "prince-canuma/Ministral-8B-Instruct-2410-HF","temperature": 0.0,"max_tokens": 16}
        ],
        'exp_name': f'MAM_streamicl_{args.bench_name}_Qwen_and_gemma_UCB',
        'bench_name': bench_cfg['bench_name'],
        'max_tokens': max_tokens,
        'do_sample': False,
        'device': args.device,
        'use_8bit': args.use_8bit,
        'Classification_rag': {
            'embedding_model': 'BAAI/bge-m3',
            'seed': 42,
            "top_k": 4,
            "order": "similar_at_top"
        },
        'SQL_rag': {
            'embedding_model': 'BAAI/bge-large-en-v1.5',
            'seed': 42,
            "top_k": 8,
            "order": "similar_at_top"
        }
    }
    agent = agent_name(llm_config)
    main(agent, bench_cfg)
