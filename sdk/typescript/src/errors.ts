/**
 * Errors thrown by the SDK's REST clients. A non-2xx answer other than 401 is
 * a FabricAPIError (./fabric), which extends DWCPError.
 */

export class DWCPError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'DWCPError';
  }
}

export class ConnectionError extends DWCPError {
  constructor(message: string) {
    super(message);
    this.name = 'ConnectionError';
  }
}

export class AuthenticationError extends DWCPError {
  constructor(message: string) {
    super(message);
    this.name = 'AuthenticationError';
  }
}

export class TimeoutError extends DWCPError {
  constructor(message: string) {
    super(message);
    this.name = 'TimeoutError';
  }
}
