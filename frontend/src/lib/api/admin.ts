import { apiClient } from './client';

// Mirrors canonicalAdminUser in backend/cmd/api-server/main.go: the id is the
// users.id uuid and liveness is the user_status enum (`status`), not a boolean.
export interface User {
  id: string;
  username: string;
  email: string;
  role: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface CreateUserRequest {
  username: string;
  email: string;
  password: string;
  role?: string;
}

export interface UpdateUserRequest {
  username?: string;
  email?: string;
  role?: string;
  active?: boolean;
}

export interface UserListResponse {
  users: User[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

// Admin API methods (/api/admin/users*, admin or super-admin)
export const adminApi = {
  // User Management
  users: {
    list: (params?: {
      page?: number | undefined;
      page_size?: number | undefined;
      search?: string | undefined;
      role?: string | undefined;
    }): Promise<UserListResponse> => {
      const query = new URLSearchParams();
      if (params?.page) query.set('page', params.page.toString());
      if (params?.page_size) query.set('page_size', params.page_size.toString());
      if (params?.search) query.set('search', params.search);
      if (params?.role) query.set('role', params.role);
      
      return apiClient.get(`/api/admin/users?${query}`);
    },
    
    create: (user: CreateUserRequest): Promise<User> => 
      apiClient.post('/api/admin/users', user),
    
    update: (id: string, user: UpdateUserRequest): Promise<User> =>
      apiClient.put(`/api/admin/users/${id}`, user),
    
    delete: (id: string): Promise<void> =>
      apiClient.delete(`/api/admin/users/${id}`),
    
    assignRoles: (id: string, roles: string[]): Promise<void> =>
      apiClient.post(`/api/admin/users/${id}/roles`, { roles }),
  },
};
