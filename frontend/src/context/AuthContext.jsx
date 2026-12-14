import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  clearStoredAuth,
  getStoredToken,
  getStoredUser,
  setStoredAuth,
} from "../services/apiClient";
import energyApi from "../services/energyApi";
import { ROLES } from "../types";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => getStoredToken());
  const [user, setUser] = useState(() => getStoredUser());
  const [sessionExpiredMessage, setSessionExpiredMessage] = useState("");

  const logout = useCallback((reason = "") => {
    clearStoredAuth();
    setToken(null);
    setUser(null);
    if (reason) {
      setSessionExpiredMessage(reason);
    }
  }, []);

  useEffect(() => {
    const onExpired = () => {
      logout("Your session has expired. Please sign in again.");
    };
    window.addEventListener("energywise:session-expired", onExpired);
    return () => window.removeEventListener("energywise:session-expired", onExpired);
  }, [logout]);

  const login = useCallback(async ({ identifier, password }) => {
    setSessionExpiredMessage("");
    const data = await energyApi.login({ identifier, password });
    setStoredAuth(data.access_token, data.user);
    setToken(data.access_token);
    setUser(data.user);
    return data.user;
  }, []);

  const value = {
    token,
    user,
    isAuthenticated: Boolean(token && user),
    isAdmin: user?.role === ROLES.ADMIN,
    role: user?.role || null,
    sessionExpiredMessage,
    clearSessionMessage: () => setSessionExpiredMessage(""),
    login,
    logout,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return ctx;
}
