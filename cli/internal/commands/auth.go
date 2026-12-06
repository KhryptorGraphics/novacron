package commands

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/novacron/cli/pkg/api"
	"github.com/novacron/cli/pkg/auth"
	"github.com/novacron/cli/pkg/config"
	"github.com/novacron/cli/pkg/service"
	"github.com/spf13/cobra"
	"golang.org/x/term"
)

// authTimeout bounds one login, logout or identity request.
const authTimeout = 30 * time.Second

// passwordEnv lets scripts pass the password without a terminal; it is read
// only when neither --password-stdin nor a terminal is available.
const passwordEnv = "NOVACRON_PASSWORD"

// NewLoginCommand creates the login command
func NewLoginCommand() *cobra.Command {
	var (
		server        string
		user          string
		passwordStdin bool
		otp           string
		backupCode    bool
	)

	cmd := &cobra.Command{
		Use:   "login",
		Short: "Log in to a NovaCron cluster",
		Long: `Log in to the current cluster (or the one named by --cluster) and store the
session in tokens.json next to the configuration file.

With --server the cluster is added to (or updated in) the configuration first,
so a fresh install needs only:

  novacron login --cluster prod --server https://novacron.example.com:8090 --user admin@example.com

The password is read from the terminal without echo, from standard input with
--password-stdin, or from $NOVACRON_PASSWORD. Accounts with two-factor
authentication are asked for a code unless --otp is given.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}

			if server != "" {
				name := clusterName
				if name == "" {
					name = "default"
				}
				existing, _ := cfg.Cluster(name)
				cluster := config.Cluster{Name: name, Server: server, Insecure: insecure}
				if existing != nil && !insecure {
					cluster.Insecure = existing.Insecure
				}
				if _, err := api.NewClient(server); err != nil {
					return err
				}
				if err := cfg.SetCluster(cluster); err != nil {
					return fmt.Errorf("failed to save the cluster: %w", err)
				}
				clusterName = name
			}

			cluster, err := targetCluster(cfg)
			if err != nil {
				return err
			}
			client, err := newClusterClient(cluster)
			if err != nil {
				return err
			}

			in := bufio.NewReader(cmd.InOrStdin())
			if user == "" {
				if user, err = promptLine(cmd, in, "User (email or username): "); err != nil {
					return err
				}
			}
			if user == "" {
				return errors.New("a user is required (--user)")
			}
			password, err := readPassword(cmd, in, passwordStdin)
			if err != nil {
				return err
			}

			req := api.LoginRequest{Password: password}
			if strings.Contains(user, "@") {
				req.Email = user
			} else {
				req.Username = user
			}

			ctx, cancel := context.WithTimeout(context.Background(), authTimeout)
			defer cancel()

			svc := service.NewAuthService(client)
			resp, err := svc.Login(ctx, req)
			if err != nil {
				return err
			}
			if resp.Requires2FA {
				if otp == "" {
					if otp, err = promptLine(cmd, in, "Two-factor code: "); err != nil {
						return err
					}
				}
				if otp == "" {
					return errors.New("this account requires a two-factor code (--otp)")
				}
				resp, err = svc.VerifyTwoFactor(ctx, api.TwoFactorLoginRequest{
					TempToken:    resp.TempToken,
					Code:         otp,
					IsBackupCode: backupCode,
				})
				if err != nil {
					return err
				}
			}

			if err := tokenStore(cfg).Save(cluster.Name, sessionFromAuth(resp, user)); err != nil {
				return fmt.Errorf("failed to save the session: %w", err)
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Logged in to %s (%s) as %s, role %s\n",
				cluster.Name, cluster.Server, orDash(resp.User.Email), orDash(resp.User.Role))
			return nil
		},
	}

	cmd.Flags().StringVar(&server, "server", "", "add or update the cluster with this API URL (http://host:port or https://host:port)")
	cmd.Flags().StringVarP(&user, "user", "u", "", "email or username")
	cmd.Flags().BoolVar(&passwordStdin, "password-stdin", false, "read the password from standard input")
	cmd.Flags().StringVar(&otp, "otp", "", "two-factor code, for accounts that require one")
	cmd.Flags().BoolVar(&backupCode, "backup-code", false, "the --otp value is a two-factor backup code")

	return cmd
}

// NewLogoutCommand creates the logout command
func NewLogoutCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "logout",
		Short: "Revoke and forget the stored session",
		Long: `Revoke the session on the server and remove it from tokens.json. The local
session is removed even when the server cannot be reached.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			cfg, err := configManager()
			if err != nil {
				return err
			}
			cluster, err := targetCluster(cfg)
			if err != nil {
				return err
			}

			store := tokenStore(cfg)
			session, err := store.Load(cluster.Name)
			if errors.Is(err, auth.ErrNoSession) {
				fmt.Fprintf(cmd.OutOrStdout(), "Not logged in to %s\n", cluster.Name)
				return nil
			}
			if err != nil {
				return err
			}

			var revokeErr error
			if session.RefreshToken != "" {
				client, err := newClusterClient(cluster)
				if err != nil {
					return err
				}
				ctx, cancel := context.WithTimeout(context.Background(), authTimeout)
				defer cancel()
				revokeErr = service.NewAuthService(client).Logout(ctx, session.RefreshToken)
			}

			if err := store.Delete(cluster.Name); err != nil {
				return fmt.Errorf("failed to remove the stored session: %w", err)
			}
			if revokeErr != nil {
				return fmt.Errorf("removed the local session, but the server did not revoke it: %w", revokeErr)
			}
			fmt.Fprintf(cmd.OutOrStdout(), "Logged out of %s\n", cluster.Name)
			return nil
		},
	}
}

// NewWhoamiCommand creates the whoami command
func NewWhoamiCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "whoami",
		Short: "Show the identity of the stored session",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			client, err := clusterAPIClient()
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(context.Background(), authTimeout)
			defer cancel()

			me, err := service.NewAuthService(client).Me(ctx)
			if err != nil {
				return err
			}

			return printPayload(cmd, me, func(w io.Writer) error {
				field(w, "Server", client.BaseURL())
				field(w, "User", orDash(me.User.Email))
				field(w, "ID", me.User.ID)
				field(w, "Role", orDash(me.User.Role))
				field(w, "Roles", orDash(strings.Join(me.User.Roles, ", ")))
				field(w, "Two-factor", yesNo(me.User.TwoFactorEnabled))
				if me.Session != nil {
					field(w, "Session", me.Session.ID)
					field(w, "Expires", orDash(me.Session.ExpiresAt))
				}
				return nil
			})
		},
	}
}

// promptLine asks for one line of input.
func promptLine(cmd *cobra.Command, in *bufio.Reader, prompt string) (string, error) {
	fmt.Fprint(cmd.ErrOrStderr(), prompt)
	line, err := in.ReadString('\n')
	if err != nil && !(errors.Is(err, io.EOF) && line != "") {
		if errors.Is(err, io.EOF) {
			return "", nil
		}
		return "", err
	}
	return strings.TrimSpace(line), nil
}

// readPassword reads the password from standard input (--password-stdin),
// the terminal without echo, or $NOVACRON_PASSWORD, in that order.
func readPassword(cmd *cobra.Command, in *bufio.Reader, fromStdin bool) (string, error) {
	if fromStdin {
		data, err := io.ReadAll(in)
		if err != nil {
			return "", fmt.Errorf("failed to read the password from standard input: %w", err)
		}
		password := strings.TrimRight(string(data), "\r\n")
		if password == "" {
			return "", errors.New("standard input carried no password")
		}
		return password, nil
	}

	if f, ok := cmd.InOrStdin().(*os.File); ok && term.IsTerminal(int(f.Fd())) {
		fmt.Fprint(cmd.ErrOrStderr(), "Password: ")
		data, err := term.ReadPassword(int(f.Fd()))
		fmt.Fprintln(cmd.ErrOrStderr())
		if err != nil {
			return "", fmt.Errorf("failed to read the password: %w", err)
		}
		return string(data), nil
	}

	if password := os.Getenv(passwordEnv); password != "" {
		return password, nil
	}
	return "", fmt.Errorf("no password: use --password-stdin, a terminal, or $%s", passwordEnv)
}
