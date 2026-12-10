export type ApiError = { code: string; message: string };

export type Pagination = {
  page: number;
  pageSize: number;
  total: number;
  totalPages: number;
  sortBy?: 'name' | 'createdAt' | 'state';
  sortDir?: 'asc' | 'desc';
};

export type ApiEnvelope<T> = {
  data: T | null;
  error: ApiError | null;
  pagination?: Pagination;
};

export type VM = {
  id: string;
  name: string;
  state: string;
  node_id: string;
  created_at: string;
  updated_at: string;
};
