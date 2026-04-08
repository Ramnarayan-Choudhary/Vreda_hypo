import sys
import os
import numpy as np
import re
import requests
from pathlib import Path
from functools import partial
from collections import Counter, defaultdict
try:
    import faiss
except ImportError:
    faiss = None

CURRENT_DIR = Path(__file__).resolve().parent
AGENTSCOPE_SRC = CURRENT_DIR.parent / 'agentscope-main' / 'src'
if str(AGENTSCOPE_SRC) not in sys.path:
    sys.path.append(str(AGENTSCOPE_SRC))

import agentscope
from agentscope.rag import KnowledgeBank
from agentscope.agents import SciAgent
from agentscope.manager import ASManager, ModelManager
from agentscope.message import Msg

from sci_team.SciTeam import Team
from utils.prompt import Prompts
from utils.scientist_utils import (
    team_description,
    convert_you_to_other,
    team_description_detail,
    read_txt_files_as_dict,
    extract_between_json_tags,
    count_team,
)

class Platform:
    r"""Platform."""
    _paper_cache = {}
    _keyword_index_cache = {}

    def __init__(self,
                 model_configuration: str = None,
                 data_dir: str = None,
                 agent_num: int = 1,
                 paper_folder_path: str = None,
                 future_paper_folder_path: str = None,
                 author_info_dir: str = None,
                 adjacency_matrix_dir: str = None,
                 adjacency_matrix_path: str = None,
                 paper_index_path: str = None,
                 future_paper_index_path: str = None,
                 agent_model_config_name: str = 'gemini_flash',
                 review_model_config_name: str = 'gemini_flash',
                 embedding_model_config_name: str = 'gemini_embedding',
                 knowledgeBank_config_dir: str = None,
                 log_dir: str = 'logs',
                 info_dir: str = "team_info",
                 hop_num: int = 2,
                 group_max_discuss_iteration: int = 7, # 6， 7
                 recent_n_team_mem_for_retrieve: int = 1,
                 team_limit: int = 2,
                 check_iter: int = 5,
                 review_num: int = 2,
                 max_teammember: int = 3, # 3， 7， 9
                 cite_number: int = 8,
                 default_mark: int = 4,
                 skip_check: bool = False,
                 over_state: int = 8,
                 begin_state: int = 1,
                 use_faiss_gpu: bool = False,
                 use_knowledge_bank: bool = False,
                 retrieval_backend: str = "keyword",
                 paper_search_backend: str = "local",
                 seed_topic: str = None,
                 ):
        data_root = Path(data_dir).expanduser().resolve() if data_dir else None

        self.agent_num = agent_num
        self.model_configuration = Path(
            model_configuration or CURRENT_DIR / "configs" / "model_configs.json",
        ).expanduser().resolve()
        self.paper_search_backend = paper_search_backend
        self.seed_topic = seed_topic
        self.use_local_corpora = self.paper_search_backend == "local"
        self.paper_folder_path = (
            self._resolve_dir_path(
                paper_folder_path,
                data_root / "papers" if data_root else None,
                "paper_folder_path",
            )
            if self.use_local_corpora
            else None
        )
        self.paper_future_folder_path = (
            self._resolve_dir_path(
                future_paper_folder_path,
                data_root / "papers_future" if data_root else None,
                "future_paper_folder_path",
            )
            if self.use_local_corpora
            else None
        )
        self.author_info_dir = self._resolve_dir_path(
            author_info_dir,
            data_root / "books" if data_root else None,
            "author_info_dir",
        )
        self.adjacency_matrix_path = self._resolve_adjacency_path(
            adjacency_matrix_path or adjacency_matrix_dir,
            data_root / "adjacency.txt" if data_root else None,
        )
        self.paper_index_path = None
        self.future_paper_index_path = None
        if retrieval_backend == "faiss" and self.use_local_corpora:
            self.paper_index_path = self._resolve_file_path(
                paper_index_path,
                data_root / "faiss_index.index" if data_root else None,
                "paper_index_path",
            )
            self.future_paper_index_path = self._resolve_file_path(
                future_paper_index_path,
                data_root / "faiss_index_future.index" if data_root else None,
                "future_paper_index_path",
            )
        self.group_max_discuss_iteration = group_max_discuss_iteration
        self.recent_n_team_mem_for_retrieve = recent_n_team_mem_for_retrieve
        self.embedding_model_config_name = embedding_model_config_name
        # how many teams for one agent is allowed
        self.team_limit = team_limit
        # how many times to try paper search
        self.check_iter = check_iter
        # the number of reviewer
        self.reviewer_num = review_num
        # the max team member in a team
        self.max_teammember = max_teammember
        # cite how many paper when generating the idea
        self.cite_number = cite_number
        # default review mark
        self.default_mark = default_mark
        # check novelty
        self.skip_check = skip_check
        # current state for the over of team activity
        self.over_state = over_state
        # current state for the begin of team activity
        self.begin_state = begin_state
        # output dir
        self.log_dir = log_dir
        self.info_dir = info_dir
        self.use_faiss_gpu = use_faiss_gpu
        self.use_knowledge_bank = use_knowledge_bank
        self.retrieval_backend = retrieval_backend
        self.semantic_scholar_api_key = os.environ.get("S2_API_KEY")

        # for quality, the team of one member will think more times
        self.think_times = max_teammember+1

        # load k-hop adjacency matrix
        self.degree_int2word = ['one', 'two', 'three', 'four', 'five']
        self.adjacency_matrix = np.loadtxt(self.adjacency_matrix_path, dtype=float)

        # check if agent_num is valid
        if self.agent_num is None:
            self.agent_num = len(self.adjacency_matrix)
        else:
            assert self.agent_num <= len(self.adjacency_matrix)

        # AgentScope keeps a process-wide singleton model registry. Clear the
        # previous configs so repeated localhost runs don't accumulate warnings.
        ASManager.get_instance().model.clear_model_configs()

        # init agentscope
        agentscope.init(model_configs=str(self.model_configuration))
        self.model_manager = ModelManager.get_instance()
        self.embedding_model = None
        if self.retrieval_backend == "faiss" or self.use_knowledge_bank:
            self.embedding_model = self.model_manager.get_model_by_config_name(
                self.embedding_model_config_name,
            )

        # init knowledge bank
        self.knowledge_bank = self.init_knowledgeBank() if self.use_knowledge_bank else None

        # init agent pool
        self.reviewer_pool = [self.init_reviewer(str(agent_id), review_model_config_name) for agent_id in range(self.reviewer_num)]
        self.agent_model_config_name = agent_model_config_name
        self.id2agent = {}
        self.agent_pool = [
            self.get_or_create_agent(f"Scientist{agent_id}")
            for agent_id in range(self.agent_num)
        ]
        # team pool
        self.team_pool = []
        agent_id = 1
        for agent in self.agent_pool[:self.agent_num]:
            team_agent = []
            team_index = []
            team_index.append(agent.name)
            team_dic = Team(team_name = str(agent_id)+','+str(1),
                            log_dir = self.log_dir,
                            info_dir = self.info_dir)
            team_dic.teammate = team_index
            if self.seed_topic:
                team_dic.topic = self.seed_topic
                team_dic.state = 3
            team_agent.append(team_dic)
            self.team_pool.append(team_agent)
            agent_id = agent_id + 1


        # init hint
        self.HostMsg = partial(Msg, name="user", role="user", echo=True)
        self.paper_dicts = self._load_cached_papers(self.paper_folder_path) if self.paper_folder_path else []
        self.paper_future_dicts = self._load_cached_papers(self.paper_future_folder_path) if self.paper_future_folder_path else []
        self.paper_index = None
        self.future_paper_index = None
        self.paper_title_index = None
        self.paper_body_index = None
        self.future_title_index = None
        self.future_body_index = None
        if self.retrieval_backend == "faiss" and self.use_local_corpora:
            self.paper_index = self._load_faiss_index(self.paper_index_path)
            self.future_paper_index = self._load_faiss_index(self.future_paper_index_path)
        elif self.use_local_corpora:
            self.paper_title_index, self.paper_body_index = self._load_cached_keyword_index(
                self.paper_folder_path,
                self.paper_dicts,
            )
            self.future_title_index, self.future_body_index = self._load_cached_keyword_index(
                self.paper_future_folder_path,
                self.paper_future_dicts,
            )

    @staticmethod
    def _resolve_dir_path(path_value, default_value, label):
        if path_value is None and default_value is None:
            raise ValueError(
                f"{label} is required. Pass --data-dir or set {label} explicitly.",
            )

        resolved = Path(path_value or default_value).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Expected directory for {label}: {resolved}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Expected directory for {label}: {resolved}")
        return str(resolved)

    @classmethod
    def _load_cached_papers(cls, folder_path):
        if folder_path not in cls._paper_cache:
            cls._paper_cache[folder_path] = read_txt_files_as_dict(folder_path)
        return cls._paper_cache[folder_path]

    @staticmethod
    def _resolve_file_path(path_value, default_value, label):
        if path_value is None and default_value is None:
            raise ValueError(
                f"{label} is required. Pass --data-dir or set {label} explicitly.",
            )

        resolved = Path(path_value or default_value).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Expected file for {label}: {resolved}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Expected file for {label}: {resolved}")
        return str(resolved)

    @staticmethod
    def _resolve_adjacency_path(path_value, default_value):
        if path_value is None and default_value is None:
            raise ValueError(
                "adjacency_matrix_path is required. Pass --data-dir or set --adjacency-path.",
            )

        resolved = Path(path_value or default_value).expanduser().resolve()
        if resolved.is_dir():
            resolved = resolved / "adjacency.txt"
        if not resolved.exists():
            raise FileNotFoundError(f"Expected adjacency file: {resolved}")
        return str(resolved)

    def _load_faiss_index(self, index_path):
        if faiss is None:
            raise ImportError(
                "FAISS is not installed. Install `faiss-cpu`, or run with "
                "`--retrieval-backend keyword`.",
            )
        index = faiss.read_index(index_path)
        if not self.use_faiss_gpu:
            return index

        if not hasattr(faiss, "StandardGpuResources"):
            print(f"FAISS GPU support is unavailable. Using CPU index: {index_path}")
            return index

        try:
            if hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0:
                resources = faiss.StandardGpuResources()
                return faiss.index_cpu_to_gpu(resources, 0, index)
        except Exception as exc:
            print(f"Falling back to CPU FAISS index for {index_path}: {exc}")

        print(f"No FAISS GPU detected. Using CPU index: {index_path}")
        return index

    def embed_text(self, text):
        if self.embedding_model is None:
            raise ValueError(
                "No embedding model is initialized for the current retrieval backend.",
            )
        response = self.embedding_model(text)
        if getattr(response, "embedding", None) is None:
            raise ValueError(
                f"Embedding model [{self.embedding_model_config_name}] did not return an embedding.",
            )
        return np.asarray(response.embedding, dtype="float32")

    @staticmethod
    def _tokenize_text(text):
        tokens = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        stopwords = {
            "about", "after", "before", "between", "could", "would", "should",
            "their", "there", "these", "those", "using", "based", "towards",
            "through", "within", "across", "under", "from", "into", "with",
            "without", "have", "has", "had", "this", "that", "than", "then",
            "them", "they", "also", "such", "more", "most", "very", "over",
            "like", "what", "when", "where", "which", "while", "into",
        }
        return [token for token in tokens if token not in stopwords]

    @staticmethod
    def _build_keyword_index(papers):
        title_index = defaultdict(list)
        body_index = defaultdict(list)
        for paper in papers:
            paper_id = paper["id"]
            for token in set(Platform._tokenize_text(paper.get("title", ""))):
                title_index[token].append(paper_id)
            for token in set(Platform._tokenize_text(paper.get("abstract", ""))):
                body_index[token].append(paper_id)
        return title_index, body_index

    @classmethod
    def _load_cached_keyword_index(cls, folder_path, papers):
        if folder_path not in cls._keyword_index_cache:
            cls._keyword_index_cache[folder_path] = cls._build_keyword_index(papers)
        return cls._keyword_index_cache[folder_path]

    @staticmethod
    def _paper_identity(paper):
        return (
            paper.get("paperId")
            or paper.get("id")
            or paper.get("url")
            or paper.get("title", "").strip().lower()
        )

    def _merge_papers(self, first, second):
        merged = []
        seen = set()
        for paper in list(first or []) + list(second or []):
            identity = self._paper_identity(paper)
            if identity in seen:
                continue
            seen.add(identity)
            merged.append(paper)
        return merged

    @staticmethod
    def _format_paper_reference(papers):
        paper_reference = ""
        for index, paper in enumerate(papers, start=1):
            paper_reference += f"Paper {index}:\n"
            paper_reference += f"Title: {paper.get('title', '')}\n"
            paper_reference += f"Abstract: {paper.get('abstract', '')}}}\n"
        return paper_reference

    def _search_semantic_scholar_papers(self, query_text, cite_number):
        api_url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query_text,
            "limit": cite_number,
            "fields": "title,abstract,year,citationCount,url,authors",
        }
        headers = {}
        if self.semantic_scholar_api_key:
            headers["x-api-key"] = self.semantic_scholar_api_key

        response = requests.get(api_url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        payload = response.json()

        papers = []
        for paper in payload.get("data", []):
            papers.append(
                {
                    "paperId": paper.get("paperId"),
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abstract", "") or "",
                    "year": paper.get("year"),
                    "citation": paper.get("citationCount"),
                    "url": paper.get("url"),
                },
            )
        return papers

    def search_papers_keyword(self, query_text, cite_number, future=False):
        if not self.use_local_corpora:
            return [], []
        papers = self.paper_future_dicts if future else self.paper_dicts
        title_index = self.future_title_index if future else self.paper_title_index
        body_index = self.future_body_index if future else self.paper_body_index

        scores = Counter()
        query_tokens = self._tokenize_text(query_text)
        for token in query_tokens:
            for paper_id in title_index.get(token, []):
                scores[paper_id] += 3
            for paper_id in body_index.get(token, []):
                scores[paper_id] += 1

        if not scores:
            fallback = papers[:cite_number]
            return fallback, [paper["id"] for paper in fallback]

        ranked_ids = [paper_id for paper_id, _ in scores.most_common(cite_number)]
        return [papers[paper_id] for paper_id in ranked_ids], ranked_ids

    def init_reviewer(self, agent_id, agent_model_config_name):
        agent = SciAgent(
            name='Paper Reviewer{}'.format(agent_id),
            model_config_name=agent_model_config_name,
            sys_prompt=Prompts.prompt_review_system,
        )
        return agent

    def init_agent(self, agent_id, agent_model_config_name, information_path):
        # load author info
        with open(information_path, 'r') as file:
            prompt = file.read()

        if self.seed_topic:
            prompt = (
                "You are a rigorous research scientist participating in a "
                "seeded hypothesis-generation workflow. The user-specified "
                "seed topic is the primary constraint and must dominate your "
                "reasoning, topic choice, paper interpretation, and idea "
                "generation. Do not drift into unrelated domains just because "
                "of your historical background.\n\n"
                f"Mandatory Seed Topic:\n{self.seed_topic}\n\n"
                "You may use the following author profile only as optional "
                "background context for reasoning style, not as permission to "
                "change the topic.\n\n"
                f"Author Background:\n{prompt}"
            )

        agent = SciAgent(
            name='Scientist{}'.format(agent_id),
            model_config_name=agent_model_config_name,
            sys_prompt=prompt,
            knowledge_id_list = ["author_information"],
            similarity_top_k=2,
            log_retrieval=False,
            recent_n_mem_for_retrieve=2,
        )

        return agent

    def get_or_create_agent(self, agent_id):
        agent_name = agent_id if isinstance(agent_id, str) else f"Scientist{agent_id}"
        if agent_name in self.id2agent:
            return self.id2agent[agent_name]

        numeric_id = str(agent_name).replace("Scientist", "")
        information_path = '{}/author_{}.txt'.format(self.author_info_dir, numeric_id)
        agent = self.init_agent(numeric_id, self.agent_model_config_name, information_path)
        if self.knowledge_bank is not None:
            self.knowledge_bank.equip(agent, agent.knowledge_id_list)
        self.id2agent[agent.name] = agent
        return agent

    def init_knowledgeBank(self):
        knowledge_bank = KnowledgeBank(configs=[])
        knowledge_bank.add_data_as_knowledge(
            knowledge_id="author_information",
            emb_model_name=self.embedding_model_config_name,
            data_dirs_and_types={
                self.author_info_dir: [".txt"],
            },
        )
        return knowledge_bank

    def select_coauthors(self,):
        team_list = self.team_pool
        scientists = self.agent_pool[:self.agent_num]
        # decide whether the scientist wants to find partners
        for agent_index in range(len(scientists)):
            # avoid too many teams
            if count_team(team_list[agent_index], self.over_state)>=self.team_limit:
                # choose to enforcely add the owner as a team
                if team_list[agent_index][0].state==1:
                    team_list[agent_index][0].state = 3 if self.seed_topic else 2
                    if self.seed_topic:
                        team_list[agent_index][0].topic = self.seed_topic
                continue
            scientists[agent_index].sys_prompt = scientists[agent_index].sys_prompt + Prompts.role
            hint = self.HostMsg(content=Prompts.ask_choice.format_map(
                {
                    "Scientist_name": scientists[agent_index].name,
                    "All_team": team_description(team_list[agent_index], self.over_state)
                },
            ),
            )
            x = scientists[agent_index].reply(hint)
            team_list[agent_index][0].log_dialogue('user',hint.content)
            team_list[agent_index][0].log_dialogue(scientists[agent_index].name,x.content)
            match = re.search(r'action\s*(\d+)', extract_between_json_tags(x.content,num=1), re.IGNORECASE)

            # when action2, the agent choose to act independently
            if int(match.group(1))==2:
                print("Single Agent Independently!")
                team_list[agent_index][0].state = 3 if self.seed_topic else 2
                if self.seed_topic:
                    team_list[agent_index][0].topic = self.seed_topic
                continue

            # use prompts to select scientists
            scientist = scientists[agent_index].name
            name = int(scientist[9:])

            arr = self.adjacency_matrix[name,:]
            arr[agent_index] = 0
            probabilities = arr / np.sum(arr)

            selected_indices = np.random.choice(len(arr), size=self.max_teammember, p=probabilities, replace=False)

            team_candidate = []
            for i in range(len(selected_indices)):
                team_candidate.append(f"Scientist{selected_indices[i]}")

            print(team_candidate)
            team_list[agent_index][0].log_dialogue(scientists[agent_index].name,','.join(team_candidate))
            is_contained = False
            for agent_list in team_list:
                for sublist in agent_list:
                    if set(sublist.teammate) == set(team_candidate) and sublist.state != self.over_state:
                        is_contained = True
                        break
                if is_contained == True:
                    break
            if is_contained == True:
                continue
            # ask each scientist to decide whether to join
            agent_candidate = self.id_to_agent(team_candidate)
            # create new team
            team_index = []
            team_index.append(scientists[agent_index].name)
            for agent in agent_candidate:
                if agent.name == scientists[agent_index].name:
                    continue
                hint = self.HostMsg(content=Prompts.to_scientist_choice.format_map({
                    "inviter_name": scientists[agent_index].name,
                    "team_member": str(team_index),
                    "personal information" : convert_you_to_other(scientists[agent_index].sys_prompt)
                }))
                # set_parsers(agent, Prompts.scientist_invite_parser)
                pattern = re.compile(r'action\s*1', re.IGNORECASE)
                # action1 means a scientist accepts the invitance
                x = agent.reply(hint, use_memory=False, use_RAG=False)
                if pattern.search(extract_between_json_tags(x.content,num=1)):
                    team_index.append(agent.name)
                team_list[agent_index][0].log_dialogue('user',hint.content)
                team_list[agent_index][0].log_dialogue(agent.name,x.content)
            # delete repeated teams
            is_contained = False
            for agent_list in team_list:
                for sublist in agent_list:
                    if set(sublist.teammate) == set(team_index) and sublist.state != self.over_state:
                        is_contained = True
                        break
                if is_contained == True:
                    break
            if is_contained == False:
                team_dic = Team(team_name = str(agent_index+1)+','+str(len(self.team_pool[agent_index])+1),
                                log_dir = self.log_dir,
                                info_dir = self.info_dir)
                team_dic.state = 3 if self.seed_topic else 2
                team_dic.teammate = team_index
                if self.seed_topic:
                    team_dic.topic = self.seed_topic
                team_list[agent_index].append(team_dic)

                # connetion between collaborators will be closer
                for member in team_dic.teammate:
                    if int(member[9:])!=agent_index:
                        self.adjacency_matrix[agent_index,int(member[9:])]=self.adjacency_matrix[agent_index,int(member[9:])]+0.2
                        self.adjacency_matrix[int(member[9:]),agent_index]=self.adjacency_matrix[int(member[9:]),agent_index]+0.2
                # summary current teams in memory
                scientists[agent_index].prompt_reply(self.HostMsg(content=team_description_detail(team_list[agent_index], self.agent_pool, self.over_state)))
            else:
                continue
        return team_list

    def id_to_agent(self, team_list):
        agent_list = []
        for agent_id in team_list:
            agent_list.append(self.get_or_create_agent(agent_id))
        return agent_list

    def agent_to_id(self, team_list):
        agent_list = []
        for agent_id in team_list:
            agent_list.append(agent_id.name)
        return agent_list

    def reference_paper(self, key_string, cite_number):
        if self.paper_search_backend == "semantic_scholar":
            selected_papers = self._search_semantic_scholar_papers(key_string, cite_number)
        elif self.retrieval_backend == "faiss":
            query_vector = np.asarray([self.embed_text(key_string)], dtype="float32")
            if query_vector.shape[1] != self.paper_index.d:
                raise ValueError(
                    "Embedding dimension mismatch: the loaded paper FAISS index "
                    f"expects {self.paper_index.d} dimensions, but "
                    f"[{self.embedding_model_config_name}] returned "
                    f"{query_vector.shape[1]}. Rebuild the FAISS indexes with the "
                    "same embedding model, or switch to --retrieval-backend keyword.",
                )
            _, I = self.paper_index.search(query_vector, cite_number)
            selected_papers = []
            for id in range(len(I[0])):
                paper_info = self.paper_dicts[I[0][id]]
                selected_papers.append(
                    {
                        "id": paper_info.get("id"),
                        "title": paper_info.get("title", ""),
                        "abstract": paper_info.get("abstract", ""),
                        "year": paper_info.get("year"),
                        "citation": paper_info.get("citation"),
                    },
                )
        else:
            matched_papers, _ = self.search_papers_keyword(
                key_string,
                cite_number,
                future=False,
            )
            selected_papers = []
            for paper in matched_papers:
                selected_papers.append(
                    {
                        "id": paper.get("id"),
                        "title": paper.get("title", ""),
                        "abstract": paper.get("abstract", ""),
                        "year": paper.get("year"),
                        "citation": paper.get("citation"),
                    },
                )
        return self._format_paper_reference(selected_papers), selected_papers

    def running(self, epochs):
        # init team_pool
        print(f'Epoch{-1}-------------------initialize team')
        self.team_pool = self.select_coauthors()
        for epoch in range(epochs):
            # state 7 is an over
            # 1. select coauthors for state 1
            # 2. select topics for state 2
            # 3. generate idea for state 3
            # 4. check novelty for state 4
            # 5. generate paper abstract for state 5
            # 6. generate paper review for state 6

            for leader_index in range(len(self.team_pool)):
                for team_index in range(len(self.team_pool[leader_index])):
                    self.team_pool[leader_index][team_index].epoch = epoch
                    self.team_pool[leader_index][team_index].action_excution(self)
                    if self.team_pool[leader_index][team_index].state == 7:
                        self.team_pool[leader_index][team_index].save_team_info()

            print(f'Epoch{epoch}-------------------begin select authors')
            self.team_pool = self.select_coauthors()
            print(f'Epoch{epoch}-------------------current action finished')
